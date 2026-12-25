// SPDX-License-Identifier: GPL-3.0-or-later
// Renderer (declarations in include/nxrt/gfx.h): swapchain or offscreen image ring, present modes, frames in flight, GPU
// timestamps, resize and minimise handling, screenshots, overlay hook.
#include <SDL3/SDL_iostream.h>
#include <SDL3/SDL_surface.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "nxrt/config.h"
#include "extras/dlssg.h"
#include "nxrt/extras.h"
#include "nxrt/frame_limiter.h"
#include "nxrt/ftrace.h"
#include "nxrt/gfx.h"
#include "nxrt/log.h"
#include "nxrt/lowlat.h"
#include "nxrt/platform.h"
#include "nxrt/present_timing.h"
#include "nxrt/text.h"
#include "extras/gpu_keepalive.h"
#include "extras/hdr_capture.h"
#include "nxrt/platform_facts.h"
#include "extras/hdr_math.h"
#include "extras/win_display.h"
#include "vk_gauges.h"

namespace nxrt::gfx {
namespace {
constexpr const char* kTag = "gfx";

struct ImageState {   // a barrier helper description
    VkImageLayout layout;
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};

void barrier(VkCommandBuffer cmd, VkImage img, const ImageState& from, const ImageState& to) {
    VkImageMemoryBarrier2 b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = from.stage;
    b.srcAccessMask = from.access;
    b.dstStageMask = to.stage;
    b.dstAccessMask = to.access;
    b.oldLayout = from.layout;
    b.newLayout = to.layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

const ImageState kUndefined = {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};   // the acquire semaphore is waited at this stage: the layout change comes after it
const ImageState kColorAtt = {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT};
const ImageState kTransferSrc = {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
const ImageState kPresent = {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_NONE, 0};

}  // namespace

// ---- names ------------------------------------------------------------------------------------------------------------
const char* present_mode_name(PresentMode m) {
    switch (m) {
        case PresentMode::Fifo: return "fifo";
        case PresentMode::FifoRelaxed: return "fifo_relaxed";
        case PresentMode::Mailbox: return "mailbox";
        case PresentMode::Immediate: return "immediate";
    }
    return "?";
}

bool parse_present_mode(const char* s, PresentMode* out) {
    if (!s) return false;
    const std::string v = nxrt::text::lower(s);
    for (PresentMode m : {PresentMode::Fifo, PresentMode::FifoRelaxed, PresentMode::Mailbox, PresentMode::Immediate})
        if (v == present_mode_name(m)) { *out = m; return true; }
    return false;
}

VkPresentModeKHR to_vk(PresentMode m) {
    switch (m) {
        case PresentMode::Fifo: return VK_PRESENT_MODE_FIFO_KHR;
        case PresentMode::FifoRelaxed: return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        case PresentMode::Mailbox: return VK_PRESENT_MODE_MAILBOX_KHR;
        case PresentMode::Immediate: return VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

// ---- PNG helpers ------------------------------------------------------------------------------------------------------
std::atomic<int> g_png_writes{0};   // screenshots requested and not yet written to disk

// Waits (at most 15 s) for screenshot files still being written; called before the test runner exits.
void wait_screenshot_writes() {
    for (int i = 0; i < 1500 && g_png_writes.load() > 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
}

bool save_png_rgba(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h) {
    SDL_Surface* s = SDL_CreateSurfaceFrom(static_cast<int>(w), static_cast<int>(h), SDL_PIXELFORMAT_RGBA32, const_cast<uint8_t*>(rgba),
                                           static_cast<int>(w * 4));
    if (!s) return false;
    const bool ok = SDL_SavePNG(s, path.c_str());
    SDL_DestroySurface(s);
    if (!ok) NXLOG_E(kTag, "could not write %s: %s", path.c_str(), SDL_GetError());
    return ok;
}

bool load_png_rgba(const std::string& path, std::vector<uint8_t>* rgba, uint32_t* w, uint32_t* h) {
    SDL_Surface* s = SDL_LoadPNG(path.c_str());
    if (!s) return false;
    SDL_Surface* c = SDL_ConvertSurface(s, SDL_PIXELFORMAT_RGBA32);
    SDL_DestroySurface(s);
    if (!c) return false;
    *w = static_cast<uint32_t>(c->w);
    *h = static_cast<uint32_t>(c->h);
    rgba->resize(static_cast<size_t>(c->w) * c->h * 4);
    for (int y = 0; y < c->h; ++y) std::memcpy(rgba->data() + static_cast<size_t>(y) * c->w * 4, static_cast<uint8_t*>(c->pixels) + static_cast<size_t>(y) * c->pitch, static_cast<size_t>(c->w) * 4);
    SDL_DestroySurface(c);
    return true;
}

ImageDiff compare_rgba(const uint8_t* a, uint32_t aw, uint32_t ah, const uint8_t* b, uint32_t bw, uint32_t bh) {
    ImageDiff d;
    d.width = aw;
    d.height = ah;
    d.same_size = aw == bw && ah == bh;
    if (!d.same_size) return d;
    const size_t px = static_cast<size_t>(aw) * ah;
    double sum = 0;
    size_t over = 0;
    for (size_t i = 0; i < px; ++i) {
        int worst = 0;
        for (int c = 0; c < 3; ++c) {
            const int df = std::abs(static_cast<int>(a[i * 4 + c]) - static_cast<int>(b[i * 4 + c]));
            sum += df;
            worst = std::max(worst, df);
        }
        d.max_abs = std::max(d.max_abs, worst);
        if (worst > 8) ++over;
    }
    d.mean_abs = px ? sum / (3.0 * static_cast<double>(px)) : 0;
    d.fraction_over_8 = px ? static_cast<double>(over) / static_cast<double>(px) : 0;
    return d;
}

// ---- renderer ---------------------------------------------------------------------------------------------------------
struct Renderer::Impl {
    Device* dev = nullptr;
    RendererDesc desc;
    bool headless = false;

    PresentMode requested = PresentMode::Fifo, active = PresentMode::Fifo;
    std::vector<VkPresentModeKHR> supported_modes;
    bool capture_supported = true;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    // display extras (S14)
    extras::OutputKind wanted = extras::OutputKind::Sdr8;     // what the settings and the surface asked for at creation
    extras::OutputKind kind = extras::OutputKind::Sdr8;       // what the swapchain in use carries
    VkColorSpaceKHR color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    uint32_t format_serial = 0;
    std::unique_ptr<extras::LowLatency> latency;
    std::unique_ptr<extras::GpuKeepAlive> keepalive;          // [gfx] gpu_keepalive (null when off)
    VkExtent2D extent = {0, 0};
    uint32_t headless_w = 0, headless_h = 0;
    struct Target {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkSemaphore render_done = VK_NULL_HANDLE;
        Image owned;    // headless images
    };
    std::vector<Target> targets;
    bool dirty = true;
    const char* dirty_why = "first frame";     // why the next recreate runs, for its log line (#1212)
    void mark_dirty(const char* why) {
        dirty = true;
        dirty_why = why;
    }
    // The swapchain is IDENTITY on a rotated surface: Android then answers every acquire and present with VK_SUBOPTIMAL_KHR, which
    // only says the picture is not pre-rotated. Rebuilding on it made a new swapchain every frame; size changes still come as
    // OUT_OF_DATE or a new window pixel size.
    bool engine_rotates = false;
    uint64_t surface_gen = 0;      // platform::surface_generation() the surface was made for
    // A surface that cannot be presented to (platform::surface_replaceable: Android): 0 x 0 for a while, SURFACE_LOST, or a swapchain that
    // could not be made. The surface and swapchain are made again from the window's current native surface every kRetryNs until a frame
    // goes out (a surface lost while the app started left the screen black for the session).
    static constexpr uint64_t kRetryNs = 250ull * 1000 * 1000;
    uint64_t unusable_since = 0, last_retry = 0;
    int retries = 0;
    bool surface_lost = false;
    // true: nothing can be presented now; retries the surface when it has been so for kRetryNs (Android only)
    bool unusable(const char* why) {
        if (!platform::surface_replaceable() || headless || platform::minimized()) return true;
        const uint64_t now = FrameLimiter::now_ns();
        if (!unusable_since) unusable_since = now;
        if (now - unusable_since >= kRetryNs && now - last_retry >= kRetryNs) {
            last_retry = now;
            ++retries;
            NXLOG_W(kTag, "swapchain: %s: surface and swapchain made again from the window's current surface (retry %d)", why, retries);
            replace_surface();
        }
        return true;
    }
    void usable() {
        if (retries) NXLOG_I(kTag, "swapchain: presenting again after %d surface retr%s", retries, retries == 1 ? "y" : "ies");
        unusable_since = last_retry = 0;
        retries = 0;
    }
    int last_px_w = -1, last_px_h = -1;

    struct Slot {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore acquire = VK_NULL_HANDLE;
        VkQueryPool queries = VK_NULL_HANDLE;
        bool ts_pending = false;
    };
    std::vector<Slot> slots;
    uint32_t cur_slot = 0, cur_image = 0;
    uint64_t frame_number = 0;
    bool in_frame = false;
    FrameInfo info;

    std::function<void(const FrameInfo&)> overlay;
    std::function<void(std::function<void()>)> submit_queue;   // [nvn] submit_thread (set_submit_queue); empty = inline
    std::function<void()> submit_drain;

    // pending capture
    // set by the thread that asks for a screenshot, read by end_frame and by capture_pending() (overlay, presenting thread)
    std::atomic<bool> cap_pending{false};
    std::string cap_path;
    std::atomic<bool> cap_bare{false};   // the pending screenshot leaves the runtime's own menus out (overlay_bare_capture)
    // the one capture slot: taken by request_screenshot / capture_next_frame (any thread: F12, tt, a mod's game thread), given back by
    // end_frame once cap_path/cap_out are consumed, so a second request never rewrites them under end_frame
    std::atomic<bool> cap_claim{false};
    std::vector<uint8_t>* cap_out = nullptr;
    uint32_t* cap_w = nullptr;
    uint32_t* cap_h = nullptr;

    RendererStats st;

    // latency probe (S18): with the frame trace on, the present submission also signals a timeline semaphore and a watcher thread
    // marks "lat.gpudone" (arg = frame id) when the GPU has finished that frame's present command buffer (and so, in queue order, the frame).
    // The same watcher gives present_timing.h its GPU-done time (e) of each recorded frame.
    VkSemaphore probe_sem = VK_NULL_HANDLE;
    uint64_t probe_next = 0;
    uint64_t probe_ids[256] = {};
    uint64_t probe_frames[256] = {};          // present_timing frame of each value (0: none)
    std::thread probe_th;
    std::atomic<bool> probe_stop{false};
    std::atomic<uint64_t> probe_published{0};

    void probe_init() {
        if (probe_sem || headless || !(ft::on() || extras::present_timing_full())) return;   // not for the counter's lag line alone
        VkSemaphoreTypeCreateInfo tci = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo ci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &tci};
        if (vkCreateSemaphore(vk(), &ci, nullptr, &probe_sem) != VK_SUCCESS) { probe_sem = VK_NULL_HANDLE; return; }
        vk_gauge_semaphores().add(1);
        probe_th = std::thread([this] {
            log_set_thread_name("lat-watch");
            static const uint16_t z = ft::zone_id("lat.gpudone");
            uint64_t v = 1;
            while (!probe_stop.load()) {
                if (probe_published.load() < v) { std::this_thread::sleep_for(std::chrono::microseconds(200)); continue; }
                VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                wi.semaphoreCount = 1;
                wi.pSemaphores = &probe_sem;
                wi.pValues = &v;
                if (vkWaitSemaphores(vk(), &wi, 50ull * 1000 * 1000) != VK_SUCCESS) continue;
                const uint64_t t = ft::now_ns();
                if (ft::on()) ft::event(z, t, t, static_cast<uint32_t>(probe_ids[v % 256]));
                if (const uint64_t f = probe_frames[v % 256]) extras::present_timing_gpu_done(f, t);
                ++v;
            }
        });
    }
    void probe_stop_join() {
        if (probe_th.joinable()) { probe_stop.store(true); probe_th.join(); }
        if (probe_sem) { vkDestroySemaphore(vk(), probe_sem, nullptr); vk_gauge_semaphores().sub(1); probe_sem = VK_NULL_HANDLE; }
    }

    // Present waiter (present_timing.h, with VK_KHR_present_wait): every present of a recorded frame carries a present id; this thread waits
    // for each in turn and reports when it reached the screen (f). It waits in steps of 8 ms holding pw_wait_mu, which recreate() and
    // destroy_all() take before the swapchain it waits on is retired (pw_live is then another handle or null and the entry is dropped).
    struct PwEntry {
        VkSwapchainKHR sc = VK_NULL_HANDLE;
        uint64_t id = 0, frame = 0, queued_ns = 0;
    };
    bool pw_on = false, pw_started = false;
    uint64_t pw_next_id = 0;                  // render thread: the last present id given out
    std::mutex pw_mu;                         // pw_q, pw_stop
    std::condition_variable pw_cv;
    std::deque<PwEntry> pw_q;
    bool pw_stop = false;
    std::mutex pw_wait_mu;                    // held during vkWaitForPresentKHR; guards pw_live
    VkSwapchainKHR pw_live = VK_NULL_HANDLE;
    bool pw2 = false;                         // the swapchain was made with PRESENT_ID_2 / PRESENT_WAIT_2 (VK_KHR_present_wait2 in place of present_wait)
    // The surface supports VK_KHR_present_id2 and present_wait2 (asked once per surface: replace_surface asks again).
    int pw2_surface = -1;
    bool pw2_surface_ok() {
        if (pw2_surface < 0) {
            VkSurfaceCapabilitiesPresentWait2KHR w2 = {VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR};
            VkSurfaceCapabilitiesPresentId2KHR i2 = {VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR, &w2};
            VkSurfaceCapabilities2KHR c2 = {VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, &i2};
            VkPhysicalDeviceSurfaceInfo2KHR si = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
            si.surface = dev->surface();
            pw2_surface = vkGetPhysicalDeviceSurfaceCapabilities2KHR(dev->physical(), &si, &c2) == VK_SUCCESS && i2.presentId2Supported && w2.presentWait2Supported;
            NXLOG_I(kTag, "present wait 2: the surface %s present id 2 and present wait 2", pw2_surface ? "supports" : "does not support");
        }
        return pw2_surface == 1;
    }
    std::thread pw_th;

    void pw_init() {
        if (pw_started) return;
        pw_started = true;
        pw_on = !headless && (dev->features().present_wait || pw2) && extras::present_timing_on();
        extras::present_timing_set_waiter(pw_on);
        if (!pw_on) return;
        {
            std::lock_guard<std::mutex> wl(pw_wait_mu);
            pw_live = swapchain;
        }
        pw_th = std::thread([this] {
            log_set_thread_name("present-wait");
            for (;;) {
                PwEntry e;
                {
                    std::unique_lock<std::mutex> lk(pw_mu);
                    pw_cv.wait(lk, [&] { return pw_stop || !pw_q.empty(); });
                    if (pw_stop) return;
                    e = pw_q.front();
                }
                VkResult r;
                {
                    std::lock_guard<std::mutex> wl(pw_wait_mu);
                    if (e.sc != pw_live || (!pw2 && !dev->features().present_wait)) r = VK_ERROR_OUT_OF_DATE_KHR;
                    else if (pw2) {
                        VkPresentWait2InfoKHR wi = {VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR};
                        wi.presentId = e.id;
                        wi.timeout = 8ull * 1000 * 1000;
                        r = vkWaitForPresent2KHR(vk(), e.sc, &wi);
                    } else {
                        r = vkWaitForPresentKHR(vk(), e.sc, e.id, 8ull * 1000 * 1000);
                    }
                }
                const uint64_t t = FrameLimiter::now_ns();
                if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) extras::present_timing_shown(e.frame, t);
                else if (r == VK_TIMEOUT && t - e.queued_ns < 500ull * 1000 * 1000) continue;    // not on the screen yet
                std::lock_guard<std::mutex> lk(pw_mu);
                if (!pw_q.empty() && pw_q.front().id == e.id) pw_q.pop_front();
            }
        });
    }
    void pw_stop_join() {
        if (!pw_th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pw_mu);
            pw_stop = true;
        }
        pw_cv.notify_all();
        pw_th.join();
    }
    void pw_set_live(VkSwapchainKHR sc, bool sc_pw2 = false) {
        std::lock_guard<std::mutex> wl(pw_wait_mu);
        pw_live = sc;
        if (sc) pw2 = sc_pw2;      // the waiter reads it under this lock
    }
    void pw_push(VkSwapchainKHR sc, uint64_t id, uint64_t frame) {
        {
            std::lock_guard<std::mutex> lk(pw_mu);
            pw_q.push_back({sc, id, frame, FrameLimiter::now_ns()});
            while (pw_q.size() > 16) pw_q.pop_front();      // the waiter fell behind (a stalled compositor): only the latest are timed
        }
        pw_cv.notify_one();
    }

    VkDevice vk() const { return dev->device(); }

    // -- present mode resolution
    PresentMode resolve(PresentMode want) const {
        if (headless) return want;
        auto has = [&](PresentMode m) { return std::find(supported_modes.begin(), supported_modes.end(), to_vk(m)) != supported_modes.end(); };
        // Guarded workaround for Mali-G720-Immortalis MC12 (#1478): prefer FIFO over 6-image mailbox swapchains on Android.
        // Opt-out via [gfx] mc12_present_fifo = false.
        if constexpr (facts::kPhone) {
            if (want != PresentMode::Fifo && dev && gfx::is_mali_g720_mc12(dev->properties()) &&
                config_get_bool("gfx", "mc12_present_fifo", true) && has(PresentMode::Fifo)) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true, std::memory_order_relaxed)) {
                    NXLOG_I(kTag,
                            "mc12_present_fifo: %s: present mode %s -> fifo (avoids 6-image mailbox swapchain; workaround for #1478; "
                            "[gfx] mc12_present_fifo = false turns it off)",
                            dev->properties().deviceName, present_mode_name(want));
                }
                return PresentMode::Fifo;
            }
        }
        if (has(want)) return want;
        switch (want) {
            case PresentMode::Mailbox: if (has(PresentMode::Immediate)) return PresentMode::Immediate; break;
            case PresentMode::Immediate: if (has(PresentMode::Mailbox)) return PresentMode::Mailbox; break;
            default: break;
        }
        return PresentMode::Fifo;
    }

    // Records the swapchain flavour in use; publishes the change.
    void set_kind(extras::OutputKind k, VkColorSpaceKHR cs, VkFormat f) {
        const bool changed = k != kind || f != format || cs != color_space;
        kind = k;
        color_space = cs;
        format = f;
        if (changed) {
            ++format_serial;
            extras::HdrState hs = extras::hdr_state();
            hs.output = k;
            if (k == extras::OutputKind::Sdr8) hs.peak_ratio = 1.0f;
            extras::hdr_set_state(hs);
        }
    }

    // The swapchain's HDR metadata (VK_EXT_hdr_metadata): the display's peak; in [hdr] mode = native the content levels are the game's own
    // declarations (NVN window content metadata, else the nn::vi extended content range). Sent again when HdrState::metadata_serial moves.
    uint32_t md_serial = 0;
    void apply_hdr_metadata() {
        const extras::HdrState hs = extras::hdr_state();
        md_serial = hs.metadata_serial;
        if (headless || !swapchain || kind == extras::OutputKind::Sdr8 || !dev->features().hdr_metadata) return;
        const bool native = hs.mode == extras::HdrMode::Native;
        VkHdrMetadataEXT md = {VK_STRUCTURE_TYPE_HDR_METADATA_EXT};
        md.displayPrimaryRed = {0.708f, 0.292f};       // BT.2020
        md.displayPrimaryGreen = {0.170f, 0.797f};
        md.displayPrimaryBlue = {0.131f, 0.046f};
        md.whitePoint = {0.3127f, 0.3290f};
        md.maxLuminance = hs.peak_nits;
        md.maxContentLightLevel = hs.peak_nits;
        if constexpr (!facts::kOnAndroid) {
            md.maxFrameAverageLightLevel = std::max(hs.paper_white_nits, hs.peak_nits * 0.25f);
        }
        if (native) {
            if constexpr (!facts::kOnAndroid) {
                const float cll = hs.game_max_cll > 0 ? hs.game_max_cll : hs.game_extended_nits;
                if (cll > 0) md.maxContentLightLevel = std::min(std::max(cll, hs.paper_white_nits), hs.peak_nits);
            }
            if (hs.game_max_fall > 0) md.maxFrameAverageLightLevel = std::min(hs.game_max_fall, md.maxContentLightLevel);
            else md.maxFrameAverageLightLevel = std::min(md.maxFrameAverageLightLevel, md.maxContentLightLevel);
        }
        vkSetHdrMetadataEXT(vk(), 1, &swapchain, &md);
    }

    // HDR decision (S14): from [hdr] and what the surface offers. Publishes the HdrState (scene_hdr, levels, peak ratio).
    void decide_output() {
        const extras::Settings es = extras::settings();
        const extras::HdrState prev = extras::hdr_state();
        extras::HdrState hs;
        // what the game declared so far (nn::vi layer ranges, NVN window HDR) survives a new decision
        hs.game_standard_nits = prev.game_standard_nits;
        hs.game_extended_nits = prev.game_extended_nits;
        hs.game_color_space = prev.game_color_space;
        hs.game_max_cll = prev.game_max_cll;
        hs.game_max_fall = prev.game_max_fall;
        hs.game_display_max_nits = prev.game_display_max_nits;
        hs.metadata_serial = prev.metadata_serial + 1;
        hs.mode = headless || extras::hdr_controls_available() ? es.hdr.mode : extras::HdrMode::Off;
        const bool forced = hs.mode == extras::HdrMode::On || hs.mode == extras::HdrMode::Native;   // Native: the game's HDR TV path, forced like On
        wanted = extras::OutputKind::Sdr8;
        if (hs.mode != extras::HdrMode::Off) {
            bool o10 = false, osc = false;
            extras::DisplayHdrInfo di;
            if (headless) {
                o10 = osc = forced;         // an offscreen image can be anything; only a forced mode asks for HDR
            } else {
                uint32_t n = 0;
                vkGetPhysicalDeviceSurfaceFormatsKHR(dev->physical(), dev->surface(), &n, nullptr);
                std::vector<VkSurfaceFormatKHR> fmts(n);
                vkGetPhysicalDeviceSurfaceFormatsKHR(dev->physical(), dev->surface(), &n, fmts.data());
                for (auto& f : fmts) {
                    if (f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT && (f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32)) o10 = true;
                    if (f.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT && f.format == VK_FORMAT_R16G16B16A16_SFLOAT) osc = true;
                }
                extras::query_display_hdr(platform::native_hwnd(), &di);
                if (di.valid && di.formats_tell) di.hdr_enabled = o10 || osc;
                NXLOG_I(kTag, "HDR: surface offers HDR10 %s, scRGB %s; display %s: hdr %s, peak %.0f nits, SDR white %.0f nits (%s)", o10 ? "yes" : "no", osc ? "yes" : "no",
                        di.monitor, di.hdr_enabled ? "on" : "off", di.max_nits, di.sdr_white_nits, di.how);
            }
            if (!headless && hs.mode == extras::HdrMode::Auto && !(di.valid && di.hdr_enabled)) {
                // the NVIDIA driver on Windows and Mesa on Wayland list HDR10 and scRGB surface formats whether or not HDR is on for the monitor, so
                // "auto" needs the system's own answer
                if (o10 || osc) NXLOG_I(kTag, "HDR: the surface lists HDR formats but the system does not report HDR on for this monitor (%s): SDR output (set [hdr] mode = on to force HDR)", di.how);
                o10 = osc = false;
            }
            const bool pick10 = es.hdr.format == extras::HdrFormat::Hdr10 ? o10 : es.hdr.format == extras::HdrFormat::ScRgb ? false : o10;
            const bool pickSc = es.hdr.format == extras::HdrFormat::ScRgb ? osc : es.hdr.format == extras::HdrFormat::Hdr10 ? false : (!o10 && osc);
            if (pick10) wanted = extras::OutputKind::Hdr10;
            else if (pickSc) wanted = extras::OutputKind::ScRgb;
            hs.scene_hdr = wanted != extras::OutputKind::Sdr8 || forced;
            hs.display_hdr = di.hdr_enabled;
            hs.display_peak_nits = di.valid ? di.max_nits : 0.0f;
            hs.display_sdr_white_nits = di.valid ? di.sdr_white_nits : 80.0f;
            extras::hdr_resolve_levels(es.hdr, hs.display_hdr, hs.display_peak_nits, hs.display_sdr_white_nits,
                                       &hs.paper_white_nits, &hs.peak_nits,
                                       hs.mode == extras::HdrMode::Native ? hs.game_standard_nits : 0.0f);
            hs.peak_ratio = wanted == extras::OutputKind::Sdr8 ? 1.0f : extras::peak_ratio(hs.peak_nits, hs.paper_white_nits, static_cast<float>(es.hdr.highlight_boost));
        }
        hs.output = extras::OutputKind::Sdr8;     // the swapchain sets the real one
        extras::hdr_set_state(hs);
        NXLOG_I(kTag, "HDR: mode %d, scene %s, wanted output %s, paper white %.0f nits, peak %.0f nits, peak ratio %.2f", static_cast<int>(hs.mode), hs.scene_hdr ? "HDR" : "SDR",
                extras::output_kind_name(wanted), hs.paper_white_nits, hs.peak_nits, hs.peak_ratio);
    }

    void destroy_targets() {
        for (auto& t : targets) {
            if (t.render_done) { vkDestroySemaphore(vk(), t.render_done, nullptr); vk_gauge_semaphores().sub(1); }
            if (headless) {
                dev->destroy_image(t.owned);
            } else if (t.view) {
                vkDestroyImageView(vk(), t.view, nullptr);
                vk_gauge_image_views().sub(1);
            }
        }
        targets.clear();
    }

    bool create_semaphore(VkSemaphore* s) {
        VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        const bool ok = vkCreateSemaphore(vk(), &si, nullptr, s) == VK_SUCCESS;
        if (ok) vk_gauge_semaphores().add(1);
        return ok;
    }

    bool recreate(uint32_t want_w, uint32_t want_h, const char* why) {
        dev->wait_idle();
        if (dev->device_lost()) return false;
        if (headless) {
            destroy_targets();
            extent = {want_w, want_h};
            VkFormat want_fmt = VK_FORMAT_B8G8R8A8_UNORM;
            extras::OutputKind got = extras::OutputKind::Sdr8;
            if (wanted != extras::OutputKind::Sdr8) {       // HDR output into an offscreen image (tests, scripted runs, screenshots of the HDR path)
                ImageDesc probe;
                probe.format = wanted == extras::OutputKind::Hdr10 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
                probe.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                if (dev->image_supported(probe)) { want_fmt = probe.format; got = wanted; }
            }
            set_kind(got, got == extras::OutputKind::Hdr10 ? VK_COLOR_SPACE_HDR10_ST2084_EXT : got == extras::OutputKind::ScRgb ? VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, want_fmt);
            const uint32_t count = desc.frames_in_flight + 1;
            for (uint32_t i = 0; i < count; ++i) {
                ImageDesc id;
                id.format = format;
                id.width = want_w;
                id.height = want_h;
                id.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                id.name = "headless color";
                Target t;
                std::string why;
                if (dev->create_image(id, &t.owned, &why) != VK_SUCCESS) {
                    NXLOG_E(kTag, "offscreen image: %s", why.c_str());
                    return false;
                }
                t.image = t.owned.image;
                t.view = t.owned.view;
                targets.push_back(t);
            }
            active = requested;
            dirty = false;
            st.swapchain_creates++;
            NXLOG_I(kTag, "offscreen targets: %u x %ux%u (%s)", count, want_w, want_h, why);
            return true;
        }

        VkPhysicalDevice pd = dev->physical();
        VkSurfaceKHR surf = dev->surface();
        VkSurfaceCapabilitiesKHR caps;
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, &caps) != VK_SUCCESS) return false;
        uint32_t n = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &n, nullptr);
        supported_modes.assign(n, VK_PRESENT_MODE_FIFO_KHR);
        vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surf, &n, supported_modes.data());
        active = resolve(extras::dlssg::ready() ? PresentMode::Immediate : requested);

        vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, nullptr);
        std::vector<VkSurfaceFormatKHR> fmts(n);
        vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surf, &n, fmts.data());
        VkSurfaceFormatKHR chosen = fmts.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : fmts[0];
        extras::OutputKind got = extras::OutputKind::Sdr8;
        if (wanted != extras::OutputKind::Sdr8) {     // HDR: the first of the wanted flavour, then the other one, then SDR
            auto find = [&](VkFormat f, VkColorSpaceKHR cs) {
                for (auto& x : fmts) if (x.format == f && x.colorSpace == cs) { chosen = x; return true; }
                return false;
            };
            const auto hdr10 = [&] { return find(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT) || find(VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT); };
            const auto scrgb = [&] { return find(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT); };
            if (wanted == extras::OutputKind::Hdr10) got = hdr10() ? extras::OutputKind::Hdr10 : scrgb() ? extras::OutputKind::ScRgb : extras::OutputKind::Sdr8;
            else got = scrgb() ? extras::OutputKind::ScRgb : hdr10() ? extras::OutputKind::Hdr10 : extras::OutputKind::Sdr8;
            if (got == extras::OutputKind::Sdr8)
                NXLOG_W(kTag, "HDR output was chosen but the surface does not offer it any more (HDR switched off?): the picture is shown as SDR");
        }
        if (got == extras::OutputKind::Sdr8) {
            for (VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {
                bool found = false;
                for (auto& f : fmts) if (f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { chosen = f; found = true; break; }
                if (found) break;
            }
        }
        VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        capture_supported = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        if (capture_supported) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        {   // the swapchain format goes through the same check as every image
            ImageDesc id;
            id.format = chosen.format;
            id.usage = usage;
            std::string why;
            if (!dev->image_supported(id, &why)) {
                NXLOG_E(kTag, "swapchain format refused: %s", why.c_str());
                return false;
            }
        }

        VkExtent2D ext = caps.currentExtent;
        if (ext.width == 0xFFFFFFFFu) {
            ext.width = std::clamp(want_w, caps.minImageExtent.width, caps.maxImageExtent.width);
            ext.height = std::clamp(want_h, caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        // The window's own pixel size wins where the surface accepts it: Android's currentExtent can lag behind the window (right after
        // an unfold it named the cover screen's 2376x968 again while the window was 2160x1856, and the compositor stretched that picture
        // over the inner screen). Surfaces whose extent is fixed (min = max = current: desktop window systems) keep it.
        if (caps.currentExtent.width != 0xFFFFFFFFu && want_w && want_h) {
            const VkExtent2D win = {std::clamp(want_w, caps.minImageExtent.width, caps.maxImageExtent.width),
                                    std::clamp(want_h, caps.minImageExtent.height, caps.maxImageExtent.height)};
            if (win.width != ext.width || win.height != ext.height) {
                NXLOG_I(kTag, "swapchain: the surface says %ux%u, the window is %ux%u: using the window's size", ext.width, ext.height, win.width, win.height);
                ext = win;
            }
        }
        if (ext.width == 0 || ext.height == 0) { extent = {0, 0}; return false; }
        // [gfx] present_scale (percent of the window, 25..100, default 100): smaller swapchain images where the surface accepts an extent
        // below its own (minImageExtent < currentExtent: Android, whose compositor scales the buffer to the window in hardware), so the
        // output passes and the overlay draw fewer pixels; the game's render scale is separate. Surfaces whose extent is fixed (desktop
        // window systems report min = max = current) keep their size. Overlay mouse positions follow (overlay.cpp handle_event).
        // With [gfx] small_targets (extras::small_targets) the low-memory profile's smaller size is for the 3D targets only.
        static const uint32_t present_pct = extras::small_targets() ? 100u
            : static_cast<uint32_t>(std::clamp<int64_t>(config_get_int("gfx", "present_scale", 100), 25, 100));
        // Not on a taller-than-wide surface of a landscape-only window (the activity turning at start): images of another size than the
        // surface then kept the Android window portrait until the next rotation; the full size is used and the next swapchain,
        // once the surface is landscape, is scaled.
        const bool turning = platform::landscape_only() && ext.width < ext.height;
        if (present_pct < 100 && caps.currentExtent.width != 0xFFFFFFFFu && !turning) {
            const VkExtent2D full = ext;
            ext.width = std::clamp(full.width * present_pct / 100, caps.minImageExtent.width, caps.maxImageExtent.width);
            ext.height = std::clamp(full.height * present_pct / 100, caps.minImageExtent.height, caps.maxImageExtent.height);
            static int logged = 0;
            if (logged < 4) {
                ++logged;
                NXLOG_I(kTag, "swapchain: [gfx] present_scale %u%%: %ux%u images for a %ux%u surface%s", present_pct, ext.width, ext.height,
                        full.width, full.height, ext.width == full.width && ext.height == full.height ? " (the surface takes no other size)" : "");
            }
        }

        uint32_t images = std::max(caps.minImageCount + (active == PresentMode::Mailbox ? 1u : 0u), desc.frames_in_flight + 1);
        if (caps.maxImageCount) images = std::min(images, caps.maxImageCount);

        VkSwapchainKHR old = swapchain;
        pw_set_live(VK_NULL_HANDLE);      // the present waiter lets go of the swapchain before it is retired
        VkSwapchainCreateInfoKHR ci = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        ci.surface = surf;
        ci.minImageCount = images;
        ci.imageFormat = chosen.format;
        ci.imageColorSpace = chosen.colorSpace;
        ci.imageExtent = ext;
        ci.imageArrayLayers = 1;
        ci.imageUsage = usage;
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        // The picture is never rendered rotated, so the swapchain asks for IDENTITY and the presentation engine rotates it to the
        // display (a phone held against its natural orientation reports ROTATE_90/270 as currentTransform; passing that on would
        // claim a pre-rotated image). Desktop surfaces report IDENTITY anyway. The first composite mode the surface offers, in
        // order of preference: desktop surfaces offer OPAQUE, Android's offer INHERIT only on some drivers.
        ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                                                                                            : caps.currentTransform;
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        for (VkCompositeAlphaFlagBitsKHR a : {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
                                              VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
            if (caps.supportedCompositeAlpha & a) { ci.compositeAlpha = a; break; }
        engine_rotates = ci.preTransform != caps.currentTransform;
        if (engine_rotates)
            NXLOG_I(kTag, "swapchain: the surface is rotated (transform 0x%x, extent %ux%u); the presentation engine rotates the picture",
                    static_cast<unsigned>(caps.currentTransform), ext.width, ext.height);
        ci.presentMode = to_vk(active);
        ci.clipped = VK_TRUE;
        ci.oldSwapchain = old;
        if (latency) latency->prepare_swapchain(&ci);
        // present_timing.h without VK_KHR_present_wait: ids and waits through the newer pair, when the surface supports them
        const bool want_pw2 = !dev->features().present_wait && dev->features().present_wait2 && extras::present_timing_on() && pw2_surface_ok();
        if (want_pw2) ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR | VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
        VkSwapchainKHR fresh = VK_NULL_HANDLE;
        VkResult r = vkCreateSwapchainKHR(vk(), &ci, nullptr, &fresh);
        dev->note_result(r, "vkCreateSwapchainKHR");
        if (r == VK_SUCCESS) vk_gauge_swapchains().add(1);
        destroy_targets();
        if (old) {
            if (latency) latency->swapchain_destroyed(old);
            vkDestroySwapchainKHR(vk(), old, nullptr);
            vk_gauge_swapchains().sub(1);
        }
        swapchain = VK_NULL_HANDLE;
        if (r != VK_SUCCESS) {
            NXLOG_E(kTag, "vkCreateSwapchainKHR failed (%d)", static_cast<int>(r));
            return false;
        }
        swapchain = fresh;
        pw_set_live(fresh, want_pw2);      // pw2: pw_init (the first present), the presents and the waiter read it
        set_kind(got, chosen.colorSpace, chosen.format);
        extent = ext;
        if (latency) latency->swapchain_created(swapchain);
        apply_hdr_metadata();
        uint32_t count = 0;
        vkGetSwapchainImagesKHR(vk(), swapchain, &count, nullptr);
        std::vector<VkImage> imgs(count);
        vkGetSwapchainImagesKHR(vk(), swapchain, &count, imgs.data());
        for (VkImage im : imgs) {
            Target t;
            t.image = im;
            VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = im;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            if (vkCreateImageView(vk(), &vi, nullptr, &t.view) != VK_SUCCESS) return false;
            vk_gauge_image_views().add(1);
            if (!create_semaphore(&t.render_done)) return false;
            targets.push_back(t);
        }
        dirty = false;
        st.swapchain_creates++;
        NXLOG_I(kTag, "swapchain %ux%u, %u images, format %d, color space %d (%s), present mode %s%s", ext.width, ext.height, count, static_cast<int>(format),
                static_cast<int>(color_space), extras::output_kind_name(kind), present_mode_name(active), active != requested ? " (requested mode not available)" : "");
        // #1212: a rebuild of a monitor-covering borderless swapchain went black on an NVIDIA desktop; the reason and the window state
        // at each create say which rebuild did it in the next log.
        char win[256];
        platform::describe_window(win, sizeof win);
        NXLOG_I(kTag, "swapchain: made because %s; requested %s, chosen %s, %u images asked (%u made), extent %ux%u (window %ux%u); %s", why,
                present_mode_name(requested), present_mode_name(active), images, count, ext.width, ext.height, want_w, want_h, win);
        return true;
    }

    void read_timestamps(Slot& s) {
        if (!s.ts_pending) return;
        s.ts_pending = false;
        uint64_t ts[2] = {};
        if (vkGetQueryPoolResults(vk(), s.queries, 0, 2, sizeof ts, ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
        const uint32_t bits = 64;   // timestampValidBits is queried by the device; assume a full counter and mask below
        (void)bits;
        const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(dev->timestamp_period_ns()) * 1e-6;
        if (ms < 0 || ms > 1000.0) return;
        st.gpu_ms_last = ms;
        st.gpu_ms_avg = st.gpu_ms_avg == 0 ? ms : st.gpu_ms_avg * 0.95 + ms * 0.05;
    }

    bool create_slots() {
        for (uint32_t i = 0; i < desc.frames_in_flight; ++i) {
            Slot s;
            VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.queueFamilyIndex = dev->queue_family();
            if (vkCreateCommandPool(vk(), &pi, nullptr, &s.pool) != VK_SUCCESS) return false;
            vk_gauge_command_pools().add(1);
            VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = s.pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(vk(), &ai, &s.cmd) != VK_SUCCESS) return false;
            vk_gauge_command_buffers().add(1);
            VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
            fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            if (vkCreateFence(vk(), &fi, nullptr, &s.fence) != VK_SUCCESS) return false;
            vk_gauge_fences().add(1);
            if (!create_semaphore(&s.acquire)) return false;
            if (dev->timestamps_supported()) {
                VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qi.queryCount = 2;
                if (vkCreateQueryPool(vk(), &qi, nullptr, &s.queries) != VK_SUCCESS) return false;
                vk_gauge_query_pools().add(1);
            }
            slots.push_back(s);
        }
        return true;
    }

    // The window got a new native surface (Android, back from the background): the swapchain belongs to the abandoned one, so it goes
    // first, then the device makes a surface for the new window and the next recreate builds a swapchain there.
    void replace_surface() {
        surface_gen = platform::surface_generation();
        dev->wait_idle();
        pw_set_live(VK_NULL_HANDLE);
        pw2_surface = -1;      // a new surface: asked again at the next swapchain
        destroy_targets();
        if (swapchain) {
            if (latency) latency->swapchain_destroyed(swapchain);
            vkDestroySwapchainKHR(vk(), swapchain, nullptr);
            vk_gauge_swapchains().sub(1);
            swapchain = VK_NULL_HANDLE;
        }
        const bool ok = dev->replace_surface();
        NXLOG_I(kTag, "swapchain: the window has a new surface (back from the background): %s", ok ? "surface and swapchain made again" : "a new surface failed");
        mark_dirty("the window got a new surface");
    }

    void destroy_all() {
        dev->wait_idle();
        pw_stop_join();
        probe_stop_join();
        for (auto& s : slots) {
            if (s.queries) { vkDestroyQueryPool(vk(), s.queries, nullptr); vk_gauge_query_pools().sub(1); }
            if (s.acquire) { vkDestroySemaphore(vk(), s.acquire, nullptr); vk_gauge_semaphores().sub(1); }
            if (s.fence) { vkDestroyFence(vk(), s.fence, nullptr); vk_gauge_fences().sub(1); }
            if (s.pool) {   // frees its command buffer
                vkDestroyCommandPool(vk(), s.pool, nullptr);
                vk_gauge_command_pools().sub(1);
                if (s.cmd) vk_gauge_command_buffers().sub(1);
            }
        }
        slots.clear();
        destroy_targets();
        if (swapchain && latency) latency->swapchain_destroyed(swapchain);
        if (swapchain) { vkDestroySwapchainKHR(vk(), swapchain, nullptr); vk_gauge_swapchains().sub(1); }
        swapchain = VK_NULL_HANDLE;
    }
};

std::unique_ptr<Renderer> Renderer::create(Device& dev, const RendererDesc& desc_in, std::string* error) {
    std::unique_ptr<Renderer> r(new Renderer());
    r->impl_ = new Impl();
    Impl& s = *r->impl_;
    s.dev = &dev;
    s.desc = desc_in;
    s.desc.frames_in_flight = static_cast<uint32_t>(std::clamp<int64_t>(config_get_int("gfx", "frames_in_flight", desc_in.frames_in_flight), 1, 3));
    PresentMode pm = desc_in.present_mode;
    const std::string cfg_pm = config_get_str("gfx", "present_mode", "");
    if (!cfg_pm.empty() && !parse_present_mode(cfg_pm.c_str(), &pm)) NXLOG_W(kTag, "unknown [gfx] present_mode '%s'", cfg_pm.c_str());
    s.requested = pm;
    s.headless = dev.headless();
    s.headless_w = desc_in.headless_width;
    s.headless_h = desc_in.headless_height;
    s.decide_output();
    s.latency = std::make_unique<extras::LowLatency>(dev);
    extras::lowlat_set(s.latency.get());
    if (!s.headless) s.keepalive = extras::GpuKeepAlive::create(dev);
    if (!s.create_slots()) {
        if (error) *error = "could not create the frame slots";
        return nullptr;
    }
    int pw = static_cast<int>(s.headless_w), ph = static_cast<int>(s.headless_h);
    if (!s.headless) platform::pixel_size(&pw, &ph);
    if (!s.headless && (pw == 0 || ph == 0)) {
        s.mark_dirty("created while minimised");   // the first begin_frame builds the swapchain
    } else if (!s.recreate(static_cast<uint32_t>(pw), static_cast<uint32_t>(ph), "renderer created")) {
        if (error) *error = "could not create the swapchain";
        return nullptr;
    }
    s.last_px_w = pw;
    s.last_px_h = ph;
    return r;
}

Renderer::~Renderer() {
    if (impl_) {
        impl_->destroy_all();
        delete impl_;
    }
}

bool Renderer::begin_frame(FrameInfo* out) {
    Impl& s = *impl_;
    if (s.dev->device_lost()) { s.st.skipped++; return false; }
    if (s.in_frame) end_frame();   // a forgotten end_frame must not wedge the slot
    int pw = static_cast<int>(s.headless_w), ph = static_cast<int>(s.headless_h);
    if (!s.headless) platform::pixel_size(&pw, &ph);
    if (!s.headless && platform::surface_generation() != s.surface_gen) s.replace_surface();   // also while the size reads 0 x 0
    if (!s.headless && (pw == 0 || ph == 0)) {
        s.unusable("the window reports 0 x 0");
        s.st.skipped++;
        return false;
    }
    if (s.surface_lost) {
        s.surface_lost = false;
        s.unusable_since = 1;   // retry at once
        s.unusable("the surface was lost");
    }
    if (pw != s.last_px_w || ph != s.last_px_h) {
        s.mark_dirty("the window pixel size changed");
        s.last_px_w = pw;
        s.last_px_h = ph;
    }
    if (s.dirty && !s.recreate(static_cast<uint32_t>(pw), static_cast<uint32_t>(ph), s.dirty_why)) {
        if (!s.headless) s.unusable("the swapchain could not be made");
        s.st.skipped++;
        return false;
    }
    if (s.extent.width == 0 || s.extent.height == 0) {
        s.st.skipped++;
        return false;
    }

    if (s.kind != extras::OutputKind::Sdr8 && extras::hdr_state().metadata_serial != s.md_serial) s.apply_hdr_metadata();   // the game declared new levels

    Impl::Slot& slot = s.slots[s.cur_slot];
    VkResult r = vkWaitForFences(s.vk(), 1, &slot.fence, VK_TRUE, UINT64_MAX);
    s.dev->note_result(r, "vkWaitForFences (present)");
    if (r != VK_SUCCESS) {
        if (!s.dev->device_lost()) NXLOG_E(kTag, "vkWaitForFences failed (%d)", static_cast<int>(r));
        s.st.skipped++;
        return false;
    }
    s.read_timestamps(slot);

    uint32_t idx = 0;
    if (s.headless) {
        idx = static_cast<uint32_t>(s.frame_number % s.targets.size());
    } else {
        r = vkAcquireNextImageKHR(s.vk(), s.swapchain, UINT64_MAX, slot.acquire, VK_NULL_HANDLE, &idx);
        s.dev->note_result(r, "vkAcquireNextImageKHR");
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_ERROR_SURFACE_LOST_KHR) {
            s.mark_dirty(r == VK_ERROR_SURFACE_LOST_KHR ? "acquire: surface lost" : "acquire: out of date");
            if (r == VK_ERROR_SURFACE_LOST_KHR) s.surface_lost = true;
            s.st.out_of_date++;
            s.st.skipped++;
            return false;
        }
        if (r == VK_SUBOPTIMAL_KHR) {
            if (!s.engine_rotates) {
                s.mark_dirty("acquire: suboptimal");     // finish this frame, rebuild before the next
                s.st.out_of_date++;
            }
        } else if (r != VK_SUCCESS) {
            if (!s.dev->device_lost()) NXLOG_E(kTag, "vkAcquireNextImageKHR failed (%d)", static_cast<int>(r));
            s.st.skipped++;
            return false;
        }
    }
    vkResetFences(s.vk(), 1, &slot.fence);
    vkResetCommandPool(s.vk(), slot.pool, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(slot.cmd, &bi);
    if (slot.queries) {
        vkCmdResetQueryPool(slot.cmd, slot.queries, 0, 2);
        vkCmdWriteTimestamp2(slot.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 0);
    }
    Impl::Target& t = s.targets[idx];
    barrier(slot.cmd, t.image, kUndefined, kColorAtt);

    s.cur_image = idx;
    s.info = FrameInfo{slot.cmd, t.image, t.view, s.format, s.extent, s.cur_slot, idx, s.frame_number, s.kind != extras::OutputKind::Sdr8};
    s.in_frame = true;
    if (out) *out = s.info;
    return true;
}

void Renderer::end_frame(SubmitPrefix* prefix) {
    Impl& s = *impl_;
    if (!s.in_frame) return;
    s.in_frame = false;
    if (s.dev->device_lost()) {
        if (prefix) prefix->submitted = false;
        return;
    }
    Impl::Slot& slot = s.slots[s.cur_slot];
    Impl::Target& t = s.targets[s.cur_image];
    if (s.overlay) s.overlay(s.info);

    const bool capturing = s.cap_pending.load(std::memory_order_acquire) && (s.headless || s.capture_supported);
    Buffer cap;
    const uint32_t w = s.extent.width, h = s.extent.height;
    const uint32_t bpp = s.format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u : 4u;
    if (capturing) {
        if (s.dev->create_buffer(static_cast<VkDeviceSize>(w) * h * bpp, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUse::Readback, &cap, "screenshot") != VK_SUCCESS) {
            NXLOG_E(kTag, "screenshot buffer allocation failed");
            if (!s.cap_path.empty()) g_png_writes.fetch_sub(1);
            // the request is dropped, not retried next frame (a retry would count its write twice): the slot is free again
            s.cap_pending.store(false, std::memory_order_relaxed);
            s.cap_bare.store(false, std::memory_order_relaxed);
            s.cap_path.clear();
            s.cap_out = nullptr;
            s.cap_w = s.cap_h = nullptr;
            s.cap_claim.store(false, std::memory_order_release);
        }
    }
    if (cap) {
        barrier(slot.cmd, t.image, kColorAtt, kTransferSrc);
        VkBufferImageCopy2 region = {VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w, h, 1};
        VkCopyImageToBufferInfo2 ci = {VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2};
        ci.srcImage = t.image;
        ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        ci.dstBuffer = cap.buffer;
        ci.regionCount = 1;
        ci.pRegions = &region;
        vkCmdCopyImageToBuffer2(slot.cmd, &ci);
        VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(slot.cmd, &di);
        if (!s.headless) barrier(slot.cmd, t.image, kTransferSrc, kPresent);
    } else if (!s.headless) {
        barrier(slot.cmd, t.image, kColorAtt, kPresent);
    }
    if (slot.queries) {
        vkCmdWriteTimestamp2(slot.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 1);
        slot.ts_pending = true;
    }
    vkEndCommandBuffer(slot.cmd);

    VkSemaphoreSubmitInfo wait = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wait.semaphore = slot.acquire;
    wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphoreSubmitInfo signal = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal.semaphore = t.render_done;
    signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    std::vector<VkCommandBufferSubmitInfo> cbs(prefix ? prefix->count + 1 : 1, VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO});
    for (uint32_t i = 0; prefix && i < prefix->count; i++) cbs[i].commandBuffer = prefix->cmds[i];
    cbs.back().commandBuffer = slot.cmd;
    VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = static_cast<uint32_t>(cbs.size());
    si.pCommandBufferInfos = cbs.data();
    VkSemaphoreSubmitInfo signals[3] = {};
    if (!s.headless) {
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &wait;
        signals[si.signalSemaphoreInfoCount++] = signal;
    }
    // split prefix ([nvn] one_submit = split): its command buffers get a VkSubmitInfo2 of their own, first in the same call, which signals
    // the timeline and does not wait for the swapchain image; the frame's own command buffer keeps the acquire wait and render_done.
    const uint32_t split_n = prefix && prefix->split ? prefix->count : 0;
    VkSemaphoreSubmitInfo pre_sig = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (prefix && prefix->timeline) {
        VkSemaphoreSubmitInfo& tl = split_n ? pre_sig : signals[si.signalSemaphoreInfoCount++];
        tl = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        tl.semaphore = prefix->timeline;
        tl.value = prefix->value;
        tl.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    si.pSignalSemaphoreInfos = signals;
    // low latency markers go outside the queue lock (they take it themselves: the validation layer wants calls on one swapchain from different threads apart)
    uint64_t present_id = 0;
    uint64_t probe_value = 0;
    const uint64_t pt_frame = s.headless ? 0 : extras::present_timing_render_frame();   // present_timing.h record of this frame (0: none)
    bool pw_wait = false;
    if (!s.headless && s.latency) {
        const uint64_t id = s.latency->present_begin();
        if (s.latency->enabled() && s.latency->backend() == extras::LowLatency::Backend::Reflex) present_id = id;
        s.pw_init();
        if (s.pw_on) {      // ids increase per swapchain; a Reflex id is used as it is (its markers carry it)
            if (!present_id && pt_frame && (s.dev->features().present_wait || s.pw2)) present_id = s.pw_next_id + 1;
            s.pw_next_id = std::max(s.pw_next_id, present_id);
            pw_wait = pt_frame && present_id;
        }
        s.probe_init();
        if (s.probe_sem) {
            probe_value = ++s.probe_next;
            s.probe_ids[probe_value % 256] = s.latency->present_sim_id();
            s.probe_frames[probe_value % 256] = pt_frame;
            VkSemaphoreSubmitInfo& pr = signals[si.signalSemaphoreInfoCount++];
            pr = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            pr.semaphore = s.probe_sem;
            pr.value = probe_value;
            pr.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }
    }
    // The submit and the present. Everything they need is copied into the job: with a submit queue ([nvn] submit_thread) it runs on that
    // thread after this function has returned (the caller drains the queue before the next begin_frame, so the frame slot, its fence and
    // the swapchain are not touched by both threads at once). A screenshot frame drains the queue at once: its copy is read back below.
    // Off (no queue): the job runs right here, as before.
    const uint32_t generation_id = s.latency ? s.latency->present_sim_id() : 0;
    auto job = [&s, generation_id, cbs = std::move(cbs), si, wait, sigs = std::vector<VkSemaphoreSubmitInfo>(signals, signals + si.signalSemaphoreInfoCount),
                fence = slot.fence, render_done = t.render_done, swapchain = s.swapchain, image = s.cur_image, present_id, probe_value, split_n, pre_sig,
                pt_frame, pw_wait, pw2_sc = s.pw2, fifo = s.active == PresentMode::Fifo, after = prefix ? prefix->after_submit : std::function<void(bool)>{}, prefix_sync = s.submit_queue ? nullptr : prefix]() mutable {
        VkSubmitInfo2 subs[2] = {};
        uint32_t nsub = 0;
        if (split_n) {
            VkSubmitInfo2& pre = subs[nsub++];
            pre = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
            pre.commandBufferInfoCount = split_n;
            pre.pCommandBufferInfos = cbs.data();
            pre.signalSemaphoreInfoCount = pre_sig.semaphore ? 1u : 0u;
            pre.pSignalSemaphoreInfos = pre_sig.semaphore ? &pre_sig : nullptr;
        }
        VkSubmitInfo2& sub = subs[nsub++];
        sub = si;
        sub.commandBufferInfoCount = static_cast<uint32_t>(cbs.size()) - split_n;
        sub.pCommandBufferInfos = cbs.data() + split_n;
        sub.pWaitSemaphoreInfos = sub.waitSemaphoreInfoCount ? &wait : nullptr;
        sub.pSignalSemaphoreInfos = sigs.data();
        bool ok = false;
        uint64_t q0 = 0, q1 = 0, held = 0;        // present_timing.h (d): the vkQueuePresentKHR call, and how long it was held
        bool presented = false;
        // [latency] vblank_lock: an early frame's present waits until just after the vblank before its slot (FIFO cannot show it before the
        // slot then); the submit goes first, the queue lock is not held while waiting
        const uint64_t hold_until = pt_frame && !s.headless ? extras::present_timing_hold_until(pt_frame, fifo) : 0;
        auto queue_present = [&] {      // under the queue lock
            static const uint16_t z_vpres = ft::zone_id("present.vk_present");
            VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &render_done;
            pi.swapchainCount = 1;
            pi.pSwapchains = &swapchain;
            pi.pImageIndices = &image;
            VkPresentIdKHR pid = {VK_STRUCTURE_TYPE_PRESENT_ID_KHR};
            VkPresentId2KHR pid2 = {VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};
            if (present_id && pw2_sc) {
                pid2.swapchainCount = 1;
                pid2.pPresentIds = &present_id;
                pi.pNext = &pid2;
            } else if (present_id) {
                pid.swapchainCount = 1;
                pid.pPresentIds = &present_id;
                pi.pNext = &pid;
            }
            const uint64_t ft0 = ft::on() ? ft::now_ns() : 0;
            if (pt_frame) q0 = FrameLimiter::now_ns();
            if (extras::dlssg::ready()) extras::dlssg::before_present(generation_id);
            const VkResult r = vkQueuePresentKHR(s.dev->queue(), &pi);
            if (extras::dlssg::ready()) extras::dlssg::after_present(generation_id);
            if (pt_frame) q1 = FrameLimiter::now_ns();
            if (ft0) ft::event(z_vpres, ft0, ft::now_ns());
            s.dev->note_result(r, "vkQueuePresentKHR");
            s.st.presents++;
            presented = r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
            if (presented && s.unusable_since) s.usable();
            if (r == VK_ERROR_OUT_OF_DATE_KHR || (r == VK_SUBOPTIMAL_KHR && !s.engine_rotates) || r == VK_ERROR_SURFACE_LOST_KHR) {
                s.mark_dirty(r == VK_ERROR_SURFACE_LOST_KHR ? "present: surface lost" : r == VK_SUBOPTIMAL_KHR ? "present: suboptimal" : "present: out of date");
                if (r == VK_ERROR_SURFACE_LOST_KHR) s.surface_lost = true;
                s.st.out_of_date++;
            } else if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && !s.dev->device_lost()) {
                NXLOG_E(kTag, "vkQueuePresentKHR failed (%d)", static_cast<int>(r));
            }
        };
        {
            std::lock_guard<std::mutex> lk(s.dev->queue_mutex());
            static const uint16_t z_vsub = ft::zone_id("present.vk_submit");
            const uint64_t ft0 = ft::on() ? ft::now_ns() : 0;
            VkResult r = vkQueueSubmit2(s.dev->queue(), nsub, subs, fence);
            // arg = command buffers in the call (the NVN batch and, with [nvn] one_submit, the parked flushes ride in it)
            if (ft0) ft::event(z_vsub, ft0, ft::now_ns(), static_cast<uint32_t>(cbs.size()));
            s.dev->note_result(r, "vkQueueSubmit2 (present)");
            if (r != VK_SUCCESS) {
                if (!s.dev->device_lost())
                    NXLOG_E(kTag, r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? "vkQueueSubmit2 failed: VK_ERROR_OUT_OF_DEVICE_MEMORY (%d)" : "vkQueueSubmit2 failed (%d)", static_cast<int>(r));
            } else if (probe_value) {
                s.probe_published.store(probe_value);
            }
            ok = r == VK_SUCCESS;
            if (prefix_sync) prefix_sync->submitted = ok;
            if (after) after(ok);
            if (ok && !s.headless && !hold_until) queue_present();
        }
        if (ok && !s.headless && hold_until) {
            const uint64_t h0 = FrameLimiter::now_ns();
            {
                NXFT("present.hold");
                FrameLimiter::sleep_until(hold_until);
            }
            held = FrameLimiter::now_ns() - h0;
            std::lock_guard<std::mutex> lk(s.dev->queue_mutex());
            queue_present();
        }
        if (presented && pt_frame) {
            extras::present_timing_queue_present(pt_frame, held, q0, q1);
            if (pw_wait) s.pw_push(swapchain, present_id, pt_frame);
        }
        if (!s.headless && s.latency) s.latency->present_end();
        if (s.keepalive) s.keepalive->note_present();
    };
    if (s.submit_queue) {
        if (prefix) prefix->queued = true;
        s.submit_queue(std::move(job));
        if (cap && s.submit_drain) s.submit_drain();   // the readback below waits on the fence: the submit must have happened
    } else {
        if (prefix) prefix->queued = false;
        job();
    }
    s.st.frames++;
    s.frame_number++;
    {   // [gfx] log_fps = 1: one line per second with the presented frame rate and the GPU time of the present command buffer (output pass, FSR 1)
        static const bool log_fps = config_get_bool("gfx", "log_fps", false);
        static uint64_t last_ns = 0, last_frames = 0;
        if (log_fps) {
            const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
            if (now - last_ns >= 1000000000ull) {
                if (last_ns) NXLOG_I(kTag, "fps %.1f, present pass GPU %.3f ms avg", static_cast<double>(s.st.frames - last_frames) * 1e9 / static_cast<double>(now - last_ns), s.st.gpu_ms_avg);
                last_ns = now;
                last_frames = s.st.frames;
            }
        }
    }
    s.cur_slot = (s.cur_slot + 1) % static_cast<uint32_t>(s.slots.size());

    if (cap) {
        vkWaitForFences(s.vk(), 1, &slot.fence, VK_TRUE, UINT64_MAX);
        std::vector<uint8_t> raw(static_cast<size_t>(w) * h * bpp);
        s.dev->invalidate_buffer(cap);
        std::memcpy(raw.data(), cap.mapped, raw.size());
        s.dev->destroy_buffer(cap);
        std::vector<uint8_t> px;
        if (s.kind != extras::OutputKind::Sdr8) {
            // HDR: the PNG is the picture clipped to SDR (paper white = 1.0); next to it a false-colour map of the brightness above paper white and a
            // PFM with the scene-linear values (1.0 = paper white), and the statistics in the log.
            const extras::HdrState hs = extras::hdr_state();
            const extras::CaptureFormat cf = s.format == VK_FORMAT_R16G16B16A16_SFLOAT ? extras::CaptureFormat::Rgba16F
                                           : s.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ? extras::CaptureFormat::A2R10G10B10 : extras::CaptureFormat::A2B10G10R10;
            std::vector<float> lin;
            std::vector<uint8_t> map;
            extras::HdrCaptureStats cs;
            if (extras::decode_hdr_capture(cf, raw.data(), w, h, hs.paper_white_nits, &lin, &px, &map, &cs)) {
                if (!s.cap_path.empty()) {
                    std::string base = s.cap_path;
                    if (base.size() > 4 && base.compare(base.size() - 4, 4, ".png") == 0) base.resize(base.size() - 4);
                    save_png_rgba(base + ".hdrmap.png", map.data(), w, h);
                    extras::write_pfm(base + ".pfm", lin, w, h, hs.paper_white_nits / 100.0f);
                    NXLOG_I(kTag, "HDR screenshot: %s (paper white %.0f nits, peak %.0f)", extras::capture_stats_line(cs).c_str(), hs.paper_white_nits, hs.peak_nits);
                }
            } else {
                px.assign(static_cast<size_t>(w) * h * 4, 0);
            }
        } else {
            px = std::move(raw);
            if (s.format == VK_FORMAT_B8G8R8A8_UNORM || s.format == VK_FORMAT_B8G8R8A8_SRGB)
                for (size_t i = 0; i < px.size(); i += 4) std::swap(px[i], px[i + 2]);
            for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;
        }
        if (!s.cap_path.empty()) {
            // the PNG encode takes seconds: write it on a worker so the frame is not held up (wait_screenshot_writes before exit)
            std::thread([path = s.cap_path, data = s.cap_out ? px : std::move(px), w, h]() {
                if (save_png_rgba(path, data.data(), w, h)) NXLOG_I(kTag, "screenshot %ux%u written to %s", w, h, path.c_str());
                g_png_writes.fetch_sub(1);
            }).detach();
        }
        if (s.cap_out) *s.cap_out = std::move(px);
        if (s.cap_w) *s.cap_w = w;
        if (s.cap_h) *s.cap_h = h;
        s.cap_pending.store(false, std::memory_order_relaxed);
        s.cap_bare.store(false, std::memory_order_relaxed);
        s.cap_path.clear();
        s.cap_out = nullptr;
        s.cap_w = s.cap_h = nullptr;
        s.cap_claim.store(false, std::memory_order_release);
        s.st.screenshots++;
    }
}

void Renderer::set_overlay_hook(std::function<void(const FrameInfo&)> hook) { impl_->overlay = std::move(hook); }
void Renderer::set_submit_queue(std::function<void(std::function<void()>)> q, std::function<void()> drain) {
    impl_->submit_queue = std::move(q);
    impl_->submit_drain = std::move(drain);
}

bool Renderer::set_present_mode(PresentMode m) {
    Impl& s = *impl_;
    // Every settings apply (and the frame rate counter, F2) asks for the present mode again. The same mode on a swapchain with nothing
    // pending keeps it: a rebuild here waited for the GPU, hitched ~250 ms and went black in borderless on an NVIDIA desktop (#1212).
    // Nothing else is refreshed through this rebuild: the HDR output is decided at creation, HDR levels go out as metadata
    // (begin_frame, metadata_serial), and the low latency mode is fixed at creation (frame cap changes: LowLatency::set_cap_fps).
    // Compared with requested, not active: an unavailable mode resolves to the same fallback again.
    const bool have = s.headless ? !s.targets.empty() : s.swapchain != VK_NULL_HANDLE;
    if (m == s.requested && have && !s.dirty) {
        NXLOG_I(kTag, "present mode %s asked again: swapchain kept (active %s)", present_mode_name(m), present_mode_name(s.active));
        return true;
    }
    s.requested = m;
    int pw = static_cast<int>(s.headless_w), ph = static_cast<int>(s.headless_h);
    if (!s.headless) platform::pixel_size(&pw, &ph);
    if (!s.headless && (pw == 0 || ph == 0)) {   // minimised: applied when the window is back
        s.mark_dirty("present mode changed while minimised");
        return true;
    }
    return s.recreate(static_cast<uint32_t>(pw), static_cast<uint32_t>(ph), "present mode changed");
}

PresentMode Renderer::requested_present_mode() const { return impl_->requested; }
PresentMode Renderer::present_mode() const { return impl_->active; }

bool Renderer::present_mode_supported(PresentMode m) const {
    if (impl_->headless) return true;
    return std::find(impl_->supported_modes.begin(), impl_->supported_modes.end(), to_vk(m)) != impl_->supported_modes.end();
}

bool Renderer::resize_headless(uint32_t w, uint32_t h) {
    Impl& s = *impl_;
    if (!s.headless || !w || !h) return false;
    s.headless_w = w;
    s.headless_h = h;
    s.mark_dirty("offscreen size changed");
    return true;
}

extras::OutputKind Renderer::output_kind() const { return impl_->kind; }
VkColorSpaceKHR Renderer::color_space() const { return impl_->color_space; }
uint32_t Renderer::format_serial() const { return impl_->format_serial; }
VkSwapchainKHR Renderer::swapchain() const { return impl_->swapchain; }
extras::LowLatency* Renderer::low_latency() { return impl_->latency.get(); }

VkExtent2D Renderer::extent() const { return impl_->extent; }
VkFormat Renderer::format() const { return impl_->format; }
uint32_t Renderer::image_count() const { return static_cast<uint32_t>(impl_->targets.size()); }
uint32_t Renderer::frames_in_flight() const { return impl_->desc.frames_in_flight; }
bool Renderer::headless() const { return impl_->headless; }

bool Renderer::request_screenshot(const std::string& png_path, bool bare) {
    if (impl_->cap_claim.exchange(true, std::memory_order_acq_rel)) return false;
    g_png_writes.fetch_add(1);   // until the worker has written the file (wait_screenshot_writes)
    impl_->cap_path = png_path;
    impl_->cap_bare.store(bare, std::memory_order_relaxed);
    impl_->cap_pending.store(true, std::memory_order_release);   // after the path is set: end_frame reads the path once it sees the flag
    return true;
}

bool Renderer::capture_next_frame(std::vector<uint8_t>* rgba, uint32_t* width, uint32_t* height) {
    if (impl_->cap_claim.exchange(true, std::memory_order_acq_rel)) return false;
    impl_->cap_out = rgba;
    impl_->cap_w = width;
    impl_->cap_h = height;
    impl_->cap_pending.store(true, std::memory_order_release);
    return true;
}

bool Renderer::capture_pending() const { return impl_->cap_pending.load(std::memory_order_relaxed); }
bool Renderer::capture_bare() const { return impl_->cap_pending.load(std::memory_order_relaxed) && impl_->cap_bare.load(std::memory_order_relaxed); }

RendererStats Renderer::stats() const { return impl_->st; }
void Renderer::wait_idle() { impl_->dev->wait_idle(); }

}  // namespace nxrt::gfx
