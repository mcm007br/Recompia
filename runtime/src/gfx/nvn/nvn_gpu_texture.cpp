// SPDX-License-Identifier: GPL-3.0-or-later
// Texture images of the NVN back end (render thread only). Each be::Texture gets one VkImage on first use (tex_gpu). The image is
// created without a view: every view (sampled, attachment, present alias) is made here and cached on the TexGpu. Formats: the NVN
// format when the GPU has it, its vk_fallback when the GPU refuses it, ASTC as BC7 when the GPU has no ASTC.
// Uploads: prepare_texture (nvn_texdata.cpp) gives the bytes, they go through a staging buffer into one buffer-to-image copy per
// level. Layouts are tracked per image (all levels and layers share one layout). Samplers are cached by their NVN state.
// Readback (download_texture) copies a render target back and tiles it into the game's storage.
#include "nvn_gpu_texture_internal.h"
#include <cstring>
#include <bit>
#include <unordered_set>

#include "nxrt/extras.h"
#include "nxrt/host_device.h"
#include "nxrt/platform.h"
#include "nxrt/platform_facts.h"
#include "nvn_thread.h"   // BigThread: the texture-arming worker gets a stack of its own (the guest code cannot exhaust it)

namespace nxrt::nvn::be {
static uint64_t g_wgen_next = 0;                        // render thread only (move_layout, the replay)

// The Vulkan side of a texture: Texture::gpu points to it (created by gpu::tex_gpu, freed by gpu::tex_destroy).
static std::mutex g_live_mu;
static std::set<struct TexGpu*> g_live_set;

Texture::~Texture() {
    if (gpu) gpu::destroy_texture_gpu(gpu);
    gpu = nullptr;
}

namespace gpu {
bool (*g_tex_touch_hook)(Frame& f, TexGpu* g, VkImageLayout to) = nullptr;

namespace tex {
std::atomic<uint64_t> g_live_images{0};
static nxrt::GaugeCounter g_gauge_textures_live("nvn.textures_live");               // TexGpu objects alive (g_live_set)
nxrt::GaugeCounter g_gauge_texture_snapshots("nvn.texture_snapshots");       // debug snapshots kept (g_snaps; the list never shrinks)

// Logs a message only the first time its key is seen (render thread only).
bool first_time(const std::string& key) {
    static std::set<std::string> seen;
    return seen.insert(key).second;
}

// A promoted image answers the 8-bit RGBA formats the game asks for (its sRGB and UNORM views) with its own format: the values are linear floats.
VkFormat promoted_view_format(const TexGpu& g, VkFormat f) {
    // An image made in its format's fallback (D24S8 as D32_SFLOAT_S8_UINT on GPUs without D24S8, e.g. AMD) answers views of the
    // NVN format with its own: before, every shader sampling such a depth buffer got the dummy view.
    if (g.fmt && f == g.fmt->vk && g.format == g.fmt->vk_fallback && f != g.format) return g.format;
    if (g.promoted && (f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_R8G8B8A8_UNORM)) return g.format;
    // Views in another NVN format of an image made in its fallback (AMD has no 24-bit depth formats) take the image's own format too:
    // depth reads as the same 0..1 values. Before, those views got the dummy, and on the Steam Deck the fog and soft particles that read
    // the depth buffer covered the ground in white.
    if (f == VK_FORMAT_D24_UNORM_S8_UINT && g.format == VK_FORMAT_D32_SFLOAT_S8_UINT) return g.format;   // a view in another NVN format
    if (f == VK_FORMAT_X8_D24_UNORM_PACK32 && g.format == VK_FORMAT_D32_SFLOAT) return g.format;
    // An ASTC view (a texture view naming its ASTC format, sRGB or not) of an image stored transcoded (BC7, or the disk cache's RGBA8/BC5)
    // reads the image's own format, as its sRGB or UNORM partner like the view asks. Mario Kart World's character and course materials
    // name their format in the view; before, they sampled the black dummy.
    // A BCn view of an image decoded from BCn (a GPU without BC: bc_decode_format) reads the image's own format the same way.
    if (g.transcoded && ((f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK) ||
                         (g.fmt && g.fmt->bc && f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK))) {
        const bool want_srgb = is_srgb(f);
        const VkFormat partner = srgb_partner(g.format);
        if (partner == VK_FORMAT_UNDEFINED) return g.format;
        const bool img_srgb = is_srgb(g.format);
        return want_srgb == img_srgb ? g.format : partner;
    }
    return f;
}

static VkImageAspectFlags aspect_bits(const FormatInfo* f) {
    switch (f->aspect) {
        case kAspectDepth: return VK_IMAGE_ASPECT_DEPTH_BIT;
        case kAspectStencil: return VK_IMAGE_ASPECT_STENCIL_BIT;
        case kAspectDepthStencil: return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default: return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

static Shape shape_of(const Texture& t) {
    const TextureBuilderInfo& b = t.b;
    Shape s;
    const bool is1d = b.target == NVN_TEXTURE_TARGET_1D || b.target == NVN_TEXTURE_TARGET_1D_ARRAY;
    const bool is3d = b.target == NVN_TEXTURE_TARGET_3D;
    s.type = is3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    s.base.width = static_cast<uint32_t>(std::max(1, b.width));
    s.base.height = is1d ? 1u : static_cast<uint32_t>(std::max(1, b.height));
    s.base.depth = is3d ? static_cast<uint32_t>(std::max(1, b.depth)) : 1u;
    s.levels = std::max<uint32_t>(1, t.levels);
    s.layers = std::max<uint32_t>(1, t.layers);
    s.cube = target_is_cube(b.target);
    if (target_is_multisample(b.target) || b.samples > 1) {
        s.samples = static_cast<uint32_t>(vk_sample_count(b.samples));
        s.levels = 1;
    }
    return s;
}

static gfx::ImageDesc make_desc(const Shape& s, VkFormat fmt, VkImageUsageFlags usage, VkImageCreateFlags flags) {
    gfx::ImageDesc d;
    d.type = s.type;
    d.format = fmt;
    d.width = s.base.width;
    d.height = s.base.height;
    d.depth = s.base.depth;
    d.mip_levels = s.levels;
    d.array_layers = s.layers;
    d.usage = usage;
    d.flags = flags;
    d.samples = static_cast<VkSampleCountFlagBits>(s.samples);
    d.create_view = false;
    d.name = "nvn texture";
    if (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) d.view_format_count = view_formats_of(fmt, d.view_formats);
    return d;
}

// ---- creation -------------------------------------------------------------------------------------------------------------
// Makes the image of t (or the failed marker when no format works). Stores the result in t->gpu, which is never null afterwards.
// A new write generation for one level (level >= 0) or for all of them (level < 0).
static void bump_gen(TexGpu& g, int level) {
    if (level >= 0) { g.wgen[std::min<uint32_t>(static_cast<uint32_t>(level), kGenLevels - 1)] = ++g_wgen_next; return; }
    for (uint64_t& w : g.wgen) w = ++g_wgen_next;
}

// Layouts nothing writes the image in: a move into any other one counts as a write of every level (or of `level` alone).
static bool read_only_layout(VkImageLayout l) {
    return l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL || l == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
           l == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR || l == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL;
}

// A side of an image made at a resolution scale: the whole pixels the scaled NVN side covers. Rounded down: a pass's viewport is the
// NVN rectangle times the scale, so a side rounded up has a last row or column whose pixel centres lie outside it, and no draw reaches
// them. An 80x45 target at 0.5 was 40x23 with 22.5 rows drawn; the 23rd row kept what the memory held, and the passes that sample the
// target by UV spread it over the bottom of the frame as a band. The 0.001 keeps a product that is whole but for the float's error.
uint32_t scaled_side(uint32_t side, float scale) { return static_cast<uint32_t>(std::floor(static_cast<float>(side) * scale + 0.001f)); }

// The image at `scale` still holds every level of the texture. A 960x540 bloom chain of 10 levels is 480x270 at 0.5, which holds 9: the
// image was refused and the texture had no image at all (#720, render scale 75% in a 1280x720 window). Such a texture keeps the NVN size.
static bool scale_keeps_levels(const Shape& s, float scale) {
    const uint32_t side = std::max(scaled_side(s.base.width, scale), scaled_side(s.base.height, scale));
    return side >= 1 && s.levels <= static_cast<uint32_t>(std::bit_width(side));
}

// [gfx] texture_cap: guest storage of the dropped levels so far (estimate: 3/4 of each capped texture), logged every 50 textures
static std::atomic<int64_t> g_cap_saved{0};
static std::atomic<uint32_t> g_cap_count{0};

TexGpu* create_texture_gpu(Texture* t, float want_scale) {
    auto* g = new TexGpu();
    { std::lock_guard<std::mutex> lk(g_live_mu); g_live_set.insert(g); }
    g_gauge_textures_live.add(1);
    t->gpu = g;
    g_bind_gen.fetch_add(1, std::memory_order_relaxed);
    const Shape s = shape_of(*t);
    g->fmt = t->fmt;
    g->type = s.type;
    g->base = s.base;
    g->levels = s.levels;
    g->layers = s.layers;
    g->cube = s.cube;
    auto fail = [&](const std::string& why) -> TexGpu* {
        NXLOG_E(kTag, "texture %u: no image (%s): the texture is not usable on the GPU", t->id, why.c_str());
        g->failed = true;
        g_bind_gen.fetch_add(1, std::memory_order_relaxed);
        counters().textures_failed.fetch_add(1);
        return g;
    };
    if (!g->fmt) return fail("no format");
    // A texture of a virtual (sparse) pool would be a fully backed image here: Mario Kart World's virtual texture caches are 8192x8192 arrays
    // of 68 layers (5.8 GB each as BC7) of which the console maps a few hundred MB of tiles. Until sparse residency images exist, such a
    // texture over [nvn] sparse_image_max_mb gets no image (it samples as missing) instead of exhausting the host's memory.
    if (t->vpool) {
        static const uint64_t max_mb = static_cast<uint64_t>(std::max<int64_t>(0, config_get_int("nvn", "sparse_image_max_mb", 1024)));
        if (max_mb && (t->storage_size >> 20) > max_mb && s.type == VK_IMAGE_TYPE_2D && !s.cube && s.samples == 1 &&
            device().features().sparse_binding && device().features().sparse_residency_image2d && config_get_bool("nvn", "sparse_residency", true)) {
            std::string why;
            if (create_sparse_texture(t, g, s, &why)) return g;
            return fail("sparse residency image: " + why);
        }
        if (max_mb && (t->storage_size >> 20) > max_mb)
            return fail("sparse texture of " + std::to_string(t->storage_size >> 20) + " MB (" + std::to_string(s.base.width) + "x" + std::to_string(s.base.height) +
                        ", " + std::to_string(s.layers) + " layers, " + std::to_string(s.levels) + " levels, NVN format " + std::to_string(t->b.format) +
                        ") is over [nvn] sparse_image_max_mb; needs sparse residency");
    }

    const gfx::DeviceFeatures& ft = device().features();
    const bool to_bc7 = g->fmt->astc && !ft.astc_ldr;
    if (to_bc7 && !ft.bc) return fail("ASTC is stored as BC7 and the GPU has no BC compression");
    const VkFormat bc7_format = g->fmt->srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
    // A disk cache entry that is not BC7 (RGBA8 for a texture BC7 cannot reproduce, BC5 for a two-channel normal map) makes the image in the
    // entry's format; prepare_texture is then told the image's format and delivers the entry's data (docs/S4f.md).
    VkFormat entry = VK_FORMAT_UNDEFINED;
    if (to_bc7 && !texprep::peek_entry_format(t, entry)) entry = cache_entry_format(*t);   // the background job already found the cache entry
    // BCn on a GPU without textureCompressionBC: the image is made in the format prepare_texture decodes the blocks into.
    const bool bc_decode = g->fmt->bc && !ft.bc;
    const VkFormat want = to_bc7 ? (entry != VK_FORMAT_UNDEFINED ? entry : bc7_format) : bc_decode ? bc_decode_format(g->fmt->vk) : g->fmt->vk;
    const VkFormat alt = to_bc7 ? (entry != VK_FORMAT_UNDEFINED ? bc7_format : VK_FORMAT_UNDEFINED) : g->fmt->vk_fallback;

    std::string why = std::string("no Vulkan format for NVN format ") + g->fmt->name;
    VkFormat chosen = VK_FORMAT_UNDEFINED;
    // [nvn] test_no_d24 = 1 (testing): behave like a GPU without 24-bit depth formats (AMD): DEPTH24 and DEPTH24_STENCIL8 get their fallback.
    static const bool no_d24 = config_get_bool("nvn", "test_no_d24", false);
    for (VkFormat c : {want, alt}) {
        if (c == VK_FORMAT_UNDEFINED) continue;
        if (no_d24 && (c == VK_FORMAT_D24_UNORM_S8_UINT || c == VK_FORMAT_X8_D24_UNORM_PACK32)) {
            if (first_time("test_no_d24")) NXLOG_I(kTag, "texture %u: %s made in its fallback format ([nvn] test_no_d24)", t->id, g->fmt->name);
            continue;
        }
        std::string r;
        if (device().image_supported(make_desc(s, c, VK_IMAGE_USAGE_SAMPLED_BIT, base_flags(s, c)), &r)) {
            chosen = c;
            break;
        }
        why = r;
    }
    if (chosen == VK_FORMAT_UNDEFINED) return fail(why);

    if (const VkFormat hf = extras::hdr_promote_target(chosen, t->b.flags, s.type == VK_IMAGE_TYPE_2D, s.levels, s.layers, s.samples, g->fmt->srgb)) {
        if (device().image_supported(make_desc(s, hf, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, base_flags(s, hf)))) {
            NXLOG_I(kTag, "texture %u: %s %ux%u (flags 0x%x) kept as float16 for the HDR scene", t->id, g->fmt->name, s.base.width, s.base.height, static_cast<unsigned>(t->b.flags));
            chosen = hf;
            g->promoted = true;
        }
    }

    g->format = chosen;
    g->transcoded = to_bc7 || bc_decode;
    if (to_bc7 && (chosen == VK_FORMAT_R8G8B8A8_UNORM || chosen == VK_FORMAT_R8G8B8A8_SRGB) && astc_quality() == AstcQuality::Uncompressed) note_uncompressed_image(*t);
    g->mutable_fmt = srgb_partner(chosen) != VK_FORMAT_UNDEFINED || bit_alias_class(chosen);
    g->aspect = aspect_bits(g->fmt);
    g->depth = (g->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;

    // Required usage is sampling. Each optional usage is kept only when the GPU accepts the image with it.
    VkImageCreateFlags flags = base_flags(s, chosen);
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    const auto add = [&](VkImageUsageFlags bit) {
        if (device().image_supported(make_desc(s, chosen, usage | bit, flags))) usage |= bit;
    };
    add(VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    add(VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (!g->depth && !is_block_format(chosen)) add(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    if (g->depth) add(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    // The console reads and writes any colour texture through an image handle; the builder's IMAGE flag is a hint the game does not always
    // set (the froxel volume of the fog is written by a vertex shader without it). Every uncompressed colour image therefore keeps the
    // storage usage when the GPU accepts the combination.
    // [gfx] storage_lazy (default on): a 2D colour image gets storage usage when a shader first binds it as a storage image
    // (tex_enable_storage), not here: storage usage can cost the image its framebuffer compression, and the game sets the IMAGE flag on
    // render targets it never stores to. 3D images keep it at creation (the fog's froxel volume is written by a vertex shader).
    static const bool storage_lazy = config_get_bool("gfx", "storage_lazy", true);
    if (storage_lazy && !g->depth && !is_block_format(chosen) && s.type == VK_IMAGE_TYPE_2D) {
        g->storage_lazy = true;
    } else if (!g->depth && !is_block_format(chosen)) {
        add(VK_IMAGE_USAGE_STORAGE_BIT);
        // sRGB formats have no storage support. The console's image stores write the raw bits (no sRGB encode), which is what a UNORM view
        // of the same image does: storage usage is then allowed through EXTENDED_USAGE when the UNORM partner can be stored to and the sRGB
        // image itself is accepted with it (Intel's Windows driver refuses sRGB + STORAGE even with EXTENDED_USAGE: the image would not be made).
        const VkFormat unorm = is_srgb(chosen) ? srgb_partner(chosen) : VK_FORMAT_UNDEFINED;
        if (!(usage & VK_IMAGE_USAGE_STORAGE_BIT) && unorm != VK_FORMAT_UNDEFINED && (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
            device().image_supported(make_desc(s, unorm, usage | VK_IMAGE_USAGE_STORAGE_BIT, flags)) &&
            device().image_supported(make_desc(s, chosen, usage | VK_IMAGE_USAGE_STORAGE_BIT, flags | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT))) {
            flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }
        if ((t->b.flags & NVN_TEXTURE_FLAGS_IMAGE) && !(usage & VK_IMAGE_USAGE_STORAGE_BIT))
            NXLOG_W(kTag, "texture %u (%s, image flag set): the GPU refuses storage usage with the other usages (flags 0x%x, usage 0x%x)", t->id, t->fmt ? t->fmt->name : "?",
                    static_cast<unsigned>(flags), static_cast<unsigned>(usage));
    }
    g->usage = usage;
    g->cflags = flags;
    bump_gen(*g, -1);

    // Resolution scale: the image is the NVN size times the scale. Other modules keep the NVN size (tex_extent) and ask tex_scale /
    // tex_image_extent where the image size matters (render area, viewports, copies, the support buffer's render_scale).
    Shape is = s;
    if (want_scale != 1.0f && !g->transcoded && !is_block_format(chosen)) {
        const uint32_t lim = device().properties().limits.maxImageDimension2D;
        const uint32_t w = scaled_side(s.base.width, want_scale), h = scaled_side(s.base.height, want_scale);
        if (w >= 1 && h >= 1 && w <= lim && h <= lim && scale_keeps_levels(s, want_scale)) {
            is.base.width = w;
            is.base.height = h;
            g->scale = want_scale;
            g->base = is.base;
            static int logged = 0;
            if (logged++ < 60)
                NXLOG_I(kTag, "texture %u: %s %ux%u (flags 0x%x, %u levels, %u layers, %u samples) rendered at %ux%u (scale %.3f)", t->id, g->fmt->name, s.base.width,
                        s.base.height, static_cast<unsigned>(t->b.flags), s.levels, s.layers, s.samples, w, h, want_scale);
        }
    }
    // [gfx] texture_cap (texture_cap_levels, nvn_texdata.cpp): an image without the top levels (half the size per level: about 75 % less
    // memory per level dropped). Views map guest levels down (tex_sampled_view), uploads skip the dropped levels and prepare_texture leaves
    // them out; derivative LOD picks the same texel density, an explicit LOD 0 reads the first kept level. The guest format is
    // block-compressed, so the game can never render or store into it, whatever usage the host image got (a decoded RGBA8 image on a GPU
    // without BC carries attachment usage), and it is never scaled.
    if (const uint32_t cap = texture_cap_levels(*t); cap && is.levels > cap) {
        is.base.width = std::max(1u, is.base.width >> cap);
        is.base.height = std::max(1u, is.base.height >> cap);
        is.levels -= cap;
        g->level_skip = cap;
        g->base = is.base;
        g->levels = is.levels;
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1) < 20)
            NXLOG_I(kTag, "texture %u: %s %ux%u, %u levels: top %u level(s) dropped ([gfx] texture_cap): image %ux%u, %u levels", t->id, g->fmt->name,
                    s.base.width, s.base.height, s.levels, cap, is.base.width, is.base.height, is.levels);
        const int64_t saved = g_cap_saved.fetch_add(static_cast<int64_t>(t->storage_size) * 3 / 4) + static_cast<int64_t>(t->storage_size) * 3 / 4;
        if (const uint32_t n = g_cap_count.fetch_add(1) + 1; n % 50 == 0)
            NXLOG_I(kTag, "texture_cap: %u textures capped, about %lld MiB of guest-format levels dropped", n, static_cast<long long>(saved >> 20));
    }
    std::string why2;
    if (device().create_image(make_desc(is, chosen, usage, flags), &g->img, &why2) != VK_SUCCESS)
        return fail("create_image: " + why2);
    g_live_images.fetch_add(1);
    counters().textures_created.fetch_add(1);
    return g;
}

// The resolution scale: the game's play settings ([display] render_scale, turned into a factor by the game module and handed over in
// gfx::tuning) or, for tests, [gfx] render_scale (a number, NXRT_GFX_RENDER_SCALE), which wins. Fixed once known: images keep their size.
// Stays 1 (not fixed) until one of them is there.
static std::atomic<float> g_render_scale{0.0f};   // the pipeline threads ask too; each computes the same value
static float render_scale_now() {
    if (const float known = g_render_scale.load(std::memory_order_relaxed); known > 0.0f) return known;
    const std::string v = nxrt::config_get_str("gfx", "render_scale", "");
    float sc = 1.0f;
    if (!v.empty()) {
        sc = static_cast<float>(std::atof(v.c_str()));
    } else {
        sc = nxrt::gfx::tuning().render_scale.load();
        if (!(sc > 0.0f)) return 1.0f;
    }
    if (!(sc > 0.0f)) sc = 1.0f;
    sc = std::clamp(sc, 0.25f, 4.0f);
    sc = std::round(sc * 1080.0f) / 1080.0f;   // a whole number of lines at 1080 (1.333 -> 4/3: 1440, not 1439)
    if (std::fabs(sc - 1.0f) < 0.01f) sc = 1.0f;
    g_render_scale.store(sc, std::memory_order_relaxed);
    NXLOG_I(kTag, "render scale %.3f (%s)", sc, v.empty() ? "play settings" : "[gfx] render_scale");
    return sc;
}

// The scale a texture gets when its image is made for a render target (after Ryujinx's TextureScaling rules): 2D colour or depth targets
// of at least 32x32, not block-compressed, not pitch-linear, and not square powers of two (shadow
// maps, LUTs). Everything else, and every texture first used another way, keeps the NVN size.
// A shadow map: a square power-of-two depth target. The render scale leaves it alone; the shadow quality setting sizes it on its own.
static bool is_shadow_map(const Texture& t) {
    return t.fmt && t.fmt->aspect != kAspectColor && t.b.target == NVN_TEXTURE_TARGET_2D && t.b.width == t.b.height && t.b.width >= 256 &&
           (t.b.width & (t.b.width - 1)) == 0 && !(t.b.flags & NVN_TEXTURE_FLAGS_LINEAR);
}

// [gfx] ui_native: the window textures (the presented picture, where a game draws its 2D after the 3D scene) are rendered at the
// swapchain's size instead of the render scale: the 2D is drawn at the screen's resolution while the 3D passes keep the low internal
// size, and the draw that copies the scene into the window texture enlarges it. 0 when off or not known yet.
static std::unordered_set<uint32_t> g_ui_depth;   // depth targets of passes on a window texture (render thread): they keep its scale
// Desktop: depth targets of passes on other colour targets (the 3D scene's). A depth target found on both sides (the game draws into the
// window texture with the scene's depth buffer: under water, behind a waterfall) cannot have both scales: it was promoted to the window's
// scale for good, and every 3D pass then dragged the G-buffer up to it and the next pass back down, remaking the targets each pass (half
// the frame rate) with the passes reading targets of other sizes (white, glowing characters and a checkered player). Then ui_native goes
// off for the rest of the run (g_ui_conflict), the old path: everything at the render scale, the present enlarges the frame.
static std::unordered_set<uint32_t> g_3d_depth;
static bool g_ui_conflict = false;
static std::atomic<float> g_ui_native_active{0.0f};
static std::atomic<bool> g_ui_native_mc12_capped{false};

// Desktop: `auto` (the default) is on while the window is larger than the game's frame (a 4K or 1440p screen with 1080p targets), except
// while the player's FSR 1 or NIS has only the present to enlarge the 3D picture in (the scene shown at 100%: the game's composite then
// enlarges the scene into the window texture with its own bilinear tap, and the upscaler the player chose would no longer reach the
// picture; below 100% the scene stretch runs it into the window texture's size). At the frame's size or smaller it leaves the old path.
// `1` always on (a smaller window shrinks the window texture too), `0` off. Live: a change rescales the window textures at their next
// pass (attach_targets).
static bool ui_native_desktop_on(float fit) {
    static const std::string v = nxrt::config_get_str("gfx", "ui_native", "auto");
    static const bool forced = nxrt::config_get_bool("gfx", "ui_native", false);
    if (v != "auto") return forced;
    const extras::UpscaleMode m = extras::upscale_mode();
    return fit > 1.0f && !((m == extras::UpscaleMode::Fsr1 || m == extras::UpscaleMode::Nis) && extras::upscale_scene_scale() >= 100);
}

// Desktop: the window textures follow the window, fitted inside it with their aspect (a 1920x1080 frame is 3840x2160 on a 4K screen,
// 1280x720 in a 1280x720 window), so the present copies them 1:1 with the nearest sampler. Remeasured when the swapchain changes size
// (a resized window, Alt+Enter); a minimized window (extent 0) keeps the last scale.
// Per texture (two divisions): a window texture whose own size changes (handheld vs docked targets, two window textures of different
// sizes) gets its own fit. Render thread only (attach_targets), like g_ui_depth.
static float ui_native_desktop_scale(const Texture& t) {
    static std::unordered_set<uint64_t> told;   // (swapchain, texture size) pairs already logged
    static VkExtent2D last{};   // the last non-zero swapchain extent: a minimized window (extent 0) keeps it
    gfx::Renderer* r = renderer();
    const VkExtent2D cur = r ? r->extent() : VkExtent2D{};
    if (cur.width && cur.height) last = cur;
    const VkExtent2D e = last;
    if (!e.width || !e.height || t.b.width <= 0 || t.b.height <= 0) return 0.0f;
    const float sc = std::min(static_cast<float>(e.width) / static_cast<float>(t.b.width), static_cast<float>(e.height) / static_cast<float>(t.b.height));
    const uint64_t key = (uint64_t{e.width} << 48) ^ (uint64_t{e.height} << 32) ^ (static_cast<uint64_t>(t.b.width) << 16) ^ static_cast<uint64_t>(t.b.height);
    if (told.insert(key).second) {
        NXLOG_I(kTag, "ui_native: window textures (%dx%d) fit the swapchain %ux%u at scale %.3f (used when [gfx] ui_native is on for it)", t.b.width,
                t.b.height, e.width, e.height, sc);
    }
    return sc;
}

static float ui_native_scale_impl(const Texture& t) {
    if constexpr (!facts::kPhone) {
        if (g_ui_conflict || t.b.width <= 0 || (!t.is_display && !g_ui_depth.count(t.id))) return 0.0f;
        const float sc = ui_native_desktop_scale(t);
        return sc > 0.0f && ui_native_desktop_on(sc) ? sc : 0.0f;
    }
    // a phone: always on (its one-step upscale to the screen depends on it), at the screen's width once (clamped to [render scale, 1]
    // of the targets)
    if (t.b.width <= 0 || (!t.is_display && !g_ui_depth.count(t.id))) return 0.0f;
    static float sc = 0.0f;
    if (sc == 0.0f) {
        gfx::Renderer* r = renderer();
        const VkExtent2D e = r ? r->extent() : VkExtent2D{};
        if (e.width == 0) return 0.0f;
        // Upright (the app's Portrait screen): a wider than tall swapchain is the activity still turning at start (the first one is
        // often made before the turn). Fixing the scale from it left the 2D at the render scale for the whole run (blurry HUD); until
        // the upright swapchain comes the textures take the render scale, then the next pass remakes them at this scale.
        if (nxrt::platform::portrait() && e.width > e.height) return 0.0f;
        const float rs = render_scale_now();
        // A phone: the swapchain's size exactly, above the game's size too (wider than the 1920-wide targets on a foldable's near-square inner screen): the
        // scene upscaler then enlarges the 3D picture in one step to the screen, the 2D is drawn at the screen's resolution and the present
        // copies it 1:1. The render scale never goes above it there (the game layer's resolution ceiling is at most the screen).
        // On both sides: 16:9 targets on a wider screen (a forced aspect) fit its height, never taller than the swapchain.
        if constexpr (facts::kPhone) {
            sc = std::max(std::min(static_cast<float>(e.width) / static_cast<float>(t.b.width), static_cast<float>(e.height) / static_cast<float>(std::max(1, t.b.height))), rs);
            // Guarded workaround for Mali-G720-Immortalis MC12 (#1478): keep ui_native at <= 1.0x so capped window/UI depth
            // targets do not get silently blown back up to 2960x1846 (1.542x). Opt-out via [gfx] mc12_ui_native_cap = false.
            if (sc > 1.0f && gfx::is_mali_g720_mc12(device().properties()) && config_get_bool("gfx", "mc12_ui_native_cap", true)) {
                const float uncapped = sc;
                sc = std::clamp(sc, rs, 1.0f);
                static std::atomic<bool> s_cap_logged{false};
                g_ui_native_mc12_capped.store(true, std::memory_order_relaxed);
                if (!s_cap_logged.exchange(true, std::memory_order_relaxed)) NXLOG_I(kTag,
                        "mc12_ui_native_cap: %s: ui_native scale %.3f -> %.3f for window textures (%dx%d, swapchain %ux%u; workaround for #1478; "
                        "[gfx] mc12_ui_native_cap = false turns it off)",
                        device().properties().deviceName, uncapped, sc, t.b.width, t.b.height, e.width, e.height);
            }
        }
        else sc = std::clamp(static_cast<float>(e.width) / static_cast<float>(t.b.width), rs, 1.0f);
        g_ui_native_active.store(sc, std::memory_order_relaxed);
        NXLOG_I(kTag, "ui_native: window textures (%dx%d) at scale %.3f (swapchain %ux%u, render scale %.3f): the 2D at the screen's resolution", t.b.width,
                t.b.height, sc, e.width, e.height, rs);
    }
    return sc;
}

static float attachment_scale(const Texture& t) {
    if (const float u = ui_native_scale_impl(t); u > 0.0f) return u;
    if (is_shadow_map(t)) {
        const float ss = shadow_map_scale_now();   // live: tex_scale_wanted differs from the image's scale, the next pass remakes it
        gfx::tuning().shadow_map_scale.store(ss, std::memory_order_relaxed);   // the performance report's settings line
        static int logged = 0;
        if (logged++ < 8) NXLOG_I(kTag, "shadow map candidate: texture %u %s %ux%u (shadow scale %.2f: rendered at %ux%u)", t.id, t.fmt->name, t.b.width, t.b.height, ss,
                                 static_cast<unsigned>(t.b.width * ss), static_cast<unsigned>(t.b.height * ss));
        return ss;
    }
    const float sc = render_scale_now();
    if (sc == 1.0f) return 1.0f;
    const TextureBuilderInfo& b = t.b;
    if (!t.fmt || t.fmt->compressed || t.fmt->block_w != 1 || t.fmt->block_h != 1) return 1.0f;
    if (b.target != NVN_TEXTURE_TARGET_2D && b.target != NVN_TEXTURE_TARGET_2D_ARRAY && b.target != NVN_TEXTURE_TARGET_2D_MULTISAMPLE &&
        b.target != NVN_TEXTURE_TARGET_2D_MULTISAMPLE_ARRAY && b.target != NVN_TEXTURE_TARGET_RECTANGLE)
        return 1.0f;
    // not the IMAGE flag: the game sets it on every render target; storage use brings a scaled image back instead (tex_rescale)
    if (b.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_VIDEO_DECODE)) return 1.0f;
    const int w = b.width, h = b.height;
    if (w < 32 || h < 32) return 1.0f;
    if (w == h && (w & (w - 1)) == 0) return 1.0f;
    if (!scale_keeps_levels(shape_of(t), sc)) return 1.0f;
    return sc;
}

// ---- barriers and copies ----------------------------------------------------------------------------------------------------
void move_layout(Frame& f, TexGpu& g, VkImageLayout to, int write_level) {
    if (g.layout == to) return;
    const bool moved = g_tex_touch_hook && g_tex_touch_hook(f, &g, to);   // true: an edge guard left the image in `to`
    if (!read_only_layout(to)) bump_gen(g, write_level);
    if (moved) return;
    // A 3D image created with 2D_ARRAY_COMPATIBLE: without maintenance9 the layer range of a barrier means all depth slices.
    const uint32_t layer_count = g.type == VK_IMAGE_TYPE_3D ? VK_REMAINING_ARRAY_LAYERS : g.layers;
    image_barrier(f.cb, g.img.image, g.layout, to, g.aspect, 0, g.levels, 0, layer_count);
    g.layout = to;
}

// Copies buffer regions (already offset to the staging buffer) into every level of the image, then leaves it readable by shaders.
void copy_regions_to_image(Frame& f, TexGpu& g, VkBuffer buf, const std::vector<VkBufferImageCopy>& regions) {
    move_layout(f, g, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(f.cb, buf, g.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()), regions.data());
    move_layout(f, g, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}
// ---- CPU writes without a flush --------------------------------------------------------------------------------------------
// A texture in a CPU_UNCACHED pool is coherent on the console: the game writes it and the GPU sees the bytes without FlushMappedRange.
// ACNH's text renderer rasterizes the glyphs it needs into such a texture (an R8 2048x4096 glyph cache) as new characters come up; an
// image uploaded once kept the old glyph set and every later new glyph drew as nothing. The storage pages of an uploaded coherent texture
// are therefore armed in one write-watch region over the heap (nxrt/write_watch.h), before the storage is read for the upload. At the start
// of every submission the pages the CPU wrote since are handed to textures_cpu_wrote, as a flush of them would be: the textures there are
// uploaded again before their next use (and armed again). A texture the GPU renders to is not armed. [nvn] tex_write_watch = auto (off on Linux) | true | false.
static mem::ww::Region* g_tex_ww = nullptr;
static bool g_tex_ww_tried = false;
static std::vector<uint64_t> g_tex_ww_pages;

static mem::ww::Region* tex_ww() {
    if (!g_tex_ww_tried) {
        g_tex_ww_tried = true;
        // auto (default): off on Linux (Proton or native). There the heap is private memory imported as amdgpu userptr BOs, and
        // making those pages read-only invalidates the BOs: the next submission loses the device (#169, Legion Go S and Steam Deck).
        const std::string v = nxrt::config_get_str("nvn", "tex_write_watch", "auto");
        const bool on = v == "auto" ? !nxrt::host_is_linux() : (v == "on" || v == "1" || v == "true");
        NXLOG_I(kTag, "tex_write_watch %s (%s%s)", on ? "on" : "off", v.c_str(),
                v == "auto" ? (nxrt::host_is_linux() ? ", Linux" : ", not Linux") : "");
        if (on && mem::heap_exists())
            g_tex_ww = mem::ww::region_create(mem::kHeapBase, mem::heap_reserved());
    }
    return g_tex_ww;
}

bool tex_ww_wanted(const Texture& t, const TexGpu& g) { return t.cpu_coherent && t.mem && t.storage_size && !g.gpu_written && tex_ww(); }

void tex_ww_arm(const Texture& t, const TexGpu& g) {
    if (!tex_ww_wanted(t, g)) return;
    mem::ww::Region* r = tex_ww();
    const uint64_t a = reinterpret_cast<uint64_t>(t.mem), base = mem::ww::region_base(r);
    if (a < base) return;
    const uint64_t first = (a - base) >> 12, last = (a + t.storage_size - 1 - base) >> 12;
    mem::ww::arm(r, first, last - first + 1);   // false: a page it cannot protect (another view, a file read in progress): not watched
}

// ---- arming off the render thread ([nvn] tex_ww_async, default on) ---------------------------------------------------------------
// arm() is a VirtualQuery walk and a VirtualProtect under the region's exclusive lock. While the game streams an area those calls took the
// render thread 60 to 490 ms a frame (the hitch line's "write-watch arming", inside "uploads"). Here the render thread hashes the storage it
// uploads from and hands the arm to one worker thread. The worker arms first and hashes the storage again: a write after the arm faults and
// is reported as before (tex_poll_cpu_writes); a write between the upload's read and the arm shows as a different hash and is reported the
// same way (textures_cpu_wrote), so the texture is uploaded again. Nothing the CPU writes is missed; the only cost is that write's re-upload.
struct ArmJob {
    Ref<Texture> t;
    uint64_t first = 0, count = 0, hash = 0, seq = 0;
};
struct ArmQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<ArmJob> q;
    std::unordered_map<Texture*, uint64_t> latest;     // newest job of a texture (older ones are skipped)
    uint64_t seq = 0;
    bool started = false;
};
static ArmQueue* g_armq = nullptr;     // never destroyed: the worker runs until the process ends
static std::mutex g_arm_import_mu;     // tex_arm_import_mutex: the worker's arms against pool_lazy's imports
static std::atomic<uint64_t> g_arm_async_jobs{0}, g_arm_async_rewritten{0};
// the hitch log: arms the worker made, and uploads it found written before its arm (uploaded again), during a slow frame
static const bool g_arm_hitch_registered =
    (nxrt::hitch_add_counter("tex_arms_async", []() -> uint64_t { return g_arm_async_jobs.load(std::memory_order_relaxed); }),
     nxrt::hitch_add_counter("tex_rewritten_before_arm", []() -> uint64_t { return g_arm_async_rewritten.load(std::memory_order_relaxed); }), true);

bool tex_ww_async_on() {
    static const bool on = nxrt::config_get_bool("nvn", "tex_ww_async", true);
    return on;
}

static void arm_worker() {
    log_set_thread_name("nvn-ww-arm");
    ArmQueue& aq = *g_armq;
    std::unique_lock<std::mutex> lk(aq.mu);
    for (;;) {
        aq.cv.wait(lk, [&] { return !aq.q.empty(); });
        ArmJob j = std::move(aq.q.front());
        aq.q.pop_front();
        Texture* t = j.t.get();
        auto it = aq.latest.find(t);
        if (it == aq.latest.end() || it->second != j.seq) continue;   // a newer upload queued its own arm
        lk.unlock();
        if (!t->destroyed.load()) {
            {
                std::lock_guard<std::mutex> ilk(g_arm_import_mu);   // not between a lazy import's forget and the import (tex_arm_import_mutex)
                mem::ww::arm(g_tex_ww, j.first, j.count);   // false: a page it cannot protect: not watched (as the synchronous arm)
            }
            uint64_t h = 0;
            const bool same = texprep::hash_storage(*t, h) && h == j.hash;   // unreadable now: reported, as a write would be
            lk.lock();
            const bool newest = aq.latest.count(t) && aq.latest[t] == j.seq;
            if (newest) aq.latest.erase(t);
            lk.unlock();
            if (!same && newest) {      // written since the upload read it (or not readable): upload it again
                g_arm_async_rewritten.fetch_add(1, std::memory_order_relaxed);
                textures_cpu_wrote(t->mem, t->storage_size);
            }
        } else {
            lk.lock();
            if (aq.latest.count(t) && aq.latest[t] == j.seq) aq.latest.erase(t);
            lk.unlock();
        }
        g_arm_async_jobs.fetch_add(1, std::memory_order_relaxed);
        j.t = Ref<Texture>();     // the texture may be destroyed here
        lk.lock();
    }
}
}  // namespace tex

float ui_native_scale(const Texture& t) { return tex::ui_native_scale_impl(t); }
// A depth target used with a window texture keeps the window texture's scale in its other passes too (without this the 2D's depth buffer was
// remade at both scales every frame, once per pass kind).
// A phone keeps the 2D at the screen's resolution for good: a window pass on a depth target of the 3D passes (the game draws a marker over
// the final picture, tested against the scene's depth, under water) takes an enlarged copy of it instead (true: tex_depth_twin). At the
// window's scale (going to 1 is for good on a phone) that target would bring every 3D pass to the window's scale for the rest of the run:
// 2400x1080 instead of 1200x540, 116-139 ms of GPU per frame instead of 50-54 on a Tensor G2.
bool ui_native_note_depth(const Texture& t, bool window_pass) {
    if (!t.fmt || t.fmt->aspect == kAspectColor) return false;
    if constexpr (!facts::kPhone) {
        if (tex::g_ui_conflict) return false;
        if (!window_pass) {
            tex::g_3d_depth.insert(t.id);
            if (!tex::g_ui_depth.count(t.id)) return false;
        } else if (!tex::g_3d_depth.count(t.id)) {
            tex::g_ui_depth.insert(t.id);
            return false;
        }
        tex::g_ui_conflict = true;
        NXLOG_W(kTag, "ui_native: depth texture %u (%dx%d) is used by a window-texture pass and by 3D passes: the 2D at the screen's resolution is "
                      "off for this run ([gfx] ui_native), everything at the render scale", t.id, t.b.width, t.b.height);
        return false;
    }
    if (!window_pass) {
        tex::g_3d_depth.insert(t.id);
        return false;
    }
    if (tex::g_3d_depth.count(t.id)) return true;
    tex::g_ui_depth.insert(t.id);
    return false;
}

std::mutex& tex_arm_import_mutex() { return g_arm_import_mu; }

namespace tex {
// Render thread, after the storage was read for an upload of content `hash` (have_hash false: unknown). Arms the pages on the worker.
void tex_ww_arm_later(Texture* t, const TexGpu& g, bool have_hash, uint64_t hash) {
    if (!tex_ww_wanted(*t, g)) return;
    if (!have_hash) { tex_ww_arm(*t, g); return; }      // nothing to compare with after the arm (storage not readable): as before
    mem::ww::Region* r = tex_ww();
    const uint64_t a = reinterpret_cast<uint64_t>(t->mem), base = mem::ww::region_base(r);
    if (a < base) return;
    if (!g_armq) g_armq = new ArmQueue();
    ArmQueue& aq = *g_armq;
    std::lock_guard<std::mutex> lk(aq.mu);
    if (!aq.started) {
        aq.started = true;
        BigThread t;
        t.start("nvn-tex-arm", 16, arm_worker);
        t.detach();
    }
    ArmJob j;
    j.t = Ref<Texture>::share(t);
    j.first = (a - base) >> 12;
    j.count = ((a + t->storage_size - 1 - base) >> 12) - j.first + 1;
    j.hash = hash;
    j.seq = ++aq.seq;
    aq.latest[t] = j.seq;
    aq.q.push_back(std::move(j));
    aq.cv.notify_one();
}
}  // namespace tex

// ---- texture interface (gpu::*, internal.h) -----------------------------------------------------------------------------
TexGpu* tex_gpu_attachment(Texture* t) {
    if (!t || t->gpu || !active()) return tex_or_null(t);
    if (texture_registry_find_alias(t)) return tex_or_null(t);   // shares the image (and its scale) of the texture it aliases
    return tex_or_null(t, attachment_scale(*t));
}

TexGpu* tex_gpu_scaled(Texture* t, float scale) { return tex_or_null(t, scale); }

float render_scale() { return render_scale_now(); }

// [gfx] shadow_map_scale (0.25..1, default 1; the phone app's "Shadow quality" row writes it): shadow maps rendered smaller than the guest
// made them (0.5: half the size per side). Multiplies the shadow quality's scale.
float shadow_map_scale_now() {
    static const float trim = static_cast<float>(std::clamp(nxrt::config_get_double("gfx", "shadow_map_scale", 1.0), 0.25, 1.0));
    return gfx::tuning().shadow_scale.load(std::memory_order_relaxed) * trim;
}

float tex_scale(Texture* t) {
    return (t && t->gpu && !t->gpu->failed) ? t->gpu->scale : 1.0f;
}

VkExtent3D tex_image_extent(Texture* t, uint32_t level) {
    TexGpu* g = tex_or_null(t);
    return g ? level_extent(g->base, level) : tex_extent(t, level);
}

float tex_scale_wanted(Texture* t) {
    TexGpu* g = tex_or_null(t);
    if (!g || g->scale_blocked || g->transcoded || is_block_format(g->format)) return g ? g->scale : 1.0f;
    return attachment_scale(*t);
}

// Remakes the image at another scale (Ryujinx scales a texture when it becomes a render target and blacklists one that cannot be
// scaled). The content is blitted over when the format allows it (otherwise it starts undefined). Going to 1 is for good. The old image
// and its views are destroyed after the frames that use them.
bool tex_rescale(Texture* t, Frame& f, float to, const char* why) {
    TexGpu* g = tex_or_null(t);
    // (the carried-clear hook runs below, once the image is really remade)
    if (!g || g->scale == to) return false;
    if (to != 1.0f && (g->scale_blocked || g->transcoded || is_block_format(g->format))) return false;
    Shape s = shape_of(*t);
    if (to != 1.0f && !scale_keeps_levels(s, to)) {   // asked by a pass whose other targets are scaled: the levels would not fit
        NXLOG_I(kTag, "texture %u: %u levels do not fit at scale %.3f: it keeps scale %.3f", t->id, s.levels, to, g->scale);
        g->scale_blocked = true;
        return false;
    }
    if (g_tex_touch_hook) g_tex_touch_hook(f, g, VK_IMAGE_LAYOUT_UNDEFINED);   // [nvn] clear_carry: a carried clear of the image goes first
    if (to != 1.0f) {
        s.base.width = scaled_side(s.base.width, to);
        s.base.height = scaled_side(s.base.height, to);
    }
    gfx::Image ni;
    std::string err;
    // the flags the image was made with: base_flags alone lacks EXTENDED_USAGE, and an sRGB image with storage usage was refused at every
    // rescale (once a frame, as the texture kept wanting its scale)
    if (device().create_image(make_desc(s, g->format, g->usage, g->cflags ? g->cflags : base_flags(s, g->format)), &ni, &err) != VK_SUCCESS) {
        NXLOG_W(kTag, "texture %u: cannot remake it at %ux%u (%s): it keeps scale %.3f", t->id, s.base.width, s.base.height, err.c_str(), g->scale);
        if (to == 1.0f || is_shadow_map(*t)) g->scale_blocked = true;   // not retried every pass (a shadow map too large for the GPU stays as it is)
        return false;
    }
    static int logged = 0;
    if (logged++ < 60)
        NXLOG_I(kTag, "texture %u: %s %dx%d now rendered at %ux%u (%s)", t->id, g->fmt ? g->fmt->name : "?", t->b.width, t->b.height, s.base.width, s.base.height, why);
    VkFormatProperties fp = {};
    vkGetPhysicalDeviceFormatProperties(device().physical(), g->format, &fp);
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const bool can_blit = g->layout != VK_IMAGE_LAYOUT_UNDEFINED && s.samples <= 1 && (fp.optimalTilingFeatures & need) == need &&
                          (g->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) && (g->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    VkImageLayout nl = VK_IMAGE_LAYOUT_UNDEFINED;
    if (can_blit) {
        move_layout(f, *g, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        image_barrier(f.cb, ni.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, g->aspect, 0, s.levels, 0, s.layers);
        std::vector<VkImageBlit> regions;
        for (uint32_t l = 0; l < s.levels; ++l) {
            const VkExtent3D a = level_extent(g->base, l), b = level_extent(s.base, l);
            VkImageBlit r = {};
            r.srcSubresource = {g->aspect, l, 0, s.layers};
            r.dstSubresource = {g->aspect, l, 0, s.layers};
            r.srcOffsets[1] = {static_cast<int32_t>(a.width), static_cast<int32_t>(a.height), 1};
            r.dstOffsets[1] = {static_cast<int32_t>(b.width), static_cast<int32_t>(b.height), 1};
            regions.push_back(r);
        }
        vkCmdBlitImage(f.cb, g->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ni.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()),
                       regions.data(), g->depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
        nl = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    }
    gfx::Image old = g->img;
    std::vector<VkImageView> views;
    g->views.clear_with([&](VkImageView v) { views.push_back(v); });
    g_bind_gen.fetch_add(1, std::memory_order_relaxed);   // the views of the old image go
    defer_destroy([old, views]() mutable {
        for (VkImageView v : views) { vkDestroyImageView(vkdev(), v, nullptr); vk_gauge_image_views().sub(1); }
        device().destroy_image(old);
    });
    g->img = ni;
    g->base = s.base;
    g->layout = nl;
    bump_gen(*g, -1);
    g->scale = to;
    // a shadow map goes back to 1 by choice and can be scaled again; so does a desktop window texture or its 2D depth ([gfx] ui_native
    // switched off live, a window the size of the targets), which grows again with the window. Storage use stays blocked for every
    // texture (imageStore coordinates are not scaled: rescaling it each pass would remake it twice a frame).
    const bool storage = why && std::strstr(why, "storage") != nullptr;
    if (to == 1.0f && !is_shadow_map(*t) && (facts::kPhone || storage || (!t->is_display && !tex::g_ui_depth.count(t->id)))) g->scale_blocked = true;
    return true;
}

// Why the polls run at the start of every replay call (contract): NVN pool memory is shared with the GPU on the console; a CPU write the
// game made before nvnQueueSubmit (and, for a cached pool, nvnMemoryPoolFlushMappedRange) is seen by the commands of that submission. Here
// the GPU reads the game's memory through device-local copies (pool mirror) and uploaded images (textures of coherent pools), so writes since
// the last replay call must invalidate them before this call's commands are recorded. The game writes pool memory between the submissions
// of one frame (uniform/vertex rings, CPU-written textures), so one poll per frame would bind stale copies to later submissions. The
// poll itself stays per call; setup_coalesce only makes it cheaper: an empty poll reads the summary (~220 words for an 8 GiB region)
// instead of every word of the bitmap.
bool setup_coalesce_on() {
    static const bool on = [] {
        const bool v = nxrt::config_get_bool("nvn", "setup_coalesce", true);
        mem::ww::set_summary_scan(v);
        NXLOG_I(kTag, "setup_coalesce %s ([nvn] setup_coalesce): write-watch polls read %s; the mirror walks %s", v ? "on" : "off",
                v ? "the summary bitmap" : "every bitmap word", v ? "the wanted page range" : "every page");
        return v;
    }();
    return on;
}

void tex_poll_cpu_writes() {
    (void)setup_coalesce_on();
    if (!g_tex_ww) return;
    g_tex_ww_pages.clear();
    const uint64_t w0 = ft::g_split_on ? mem::ww::take_stats().words : 0;
    mem::ww::take_written(g_tex_ww, g_tex_ww_pages);
    if (ft::g_split_on) {
        ft::split_count(ft::kCntTexPoll);
        if (g_tex_ww_pages.empty()) ft::split_count(ft::kCntTexPollEmpty);
        ft::split_add(ft::kCntTexPages, g_tex_ww_pages.size());
        ft::split_add(ft::kCntWwWords, mem::ww::take_stats().words - w0);
    }
    if (g_tex_ww_pages.empty()) return;
    std::sort(g_tex_ww_pages.begin(), g_tex_ww_pages.end());
    const uint64_t base = mem::ww::region_base(g_tex_ww);
    for (size_t i = 0; i < g_tex_ww_pages.size();) {
        size_t j = i + 1;
        while (j < g_tex_ww_pages.size() && g_tex_ww_pages[j] <= g_tex_ww_pages[j - 1] + 1) ++j;   // a run of written pages: one call
        textures_cpu_wrote(reinterpret_cast<const void*>(base + (g_tex_ww_pages[i] << 12)), (g_tex_ww_pages[j - 1] - g_tex_ww_pages[i] + 1) << 12);
        i = j;
    }
}

void tex_transition(Texture* t, Frame& f, VkImageLayout layout) {
    TexGpu* g = tex_or_null(t);
    if (g) move_layout(f, *g, layout);
}

VkImageLayout tex_layout(Texture* t) {
    return (t && t->gpu && !t->gpu->failed) ? t->gpu->layout : VK_IMAGE_LAYOUT_UNDEFINED;
}

void tex_sparse_before_copy(Texture* t, uint32_t layer, uint32_t level) {
    TexGpu* g = tex_or_null(t);
    if (g && g->sparse) sparse_bind_for_copy(t, *g, layer, level);
}

void tex_transition_attach(Texture* t, Frame& f, VkImageLayout layout, uint32_t level) {
    TexGpu* g = tex_or_null(t);
    if (g) move_layout(f, *g, layout, static_cast<int>(level));
}

// An edge guard's barriers: the stages and accesses follow the layouts as image_barrier's narrow masks do (layout_scope, nvn_gpu.cpp), with the
// feedback loop layout named too (its draws write it as an attachment and sample it in their shaders) and the copy stages on the
// guard's side. A layout these do not name keeps all commands and all memory.
void tex_edge_barrier(Frame& f, Texture* const* ts, size_t n, VkImageLayout to, bool enter) {
    constexpr VkPipelineStageFlags2 kCopy = VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT;
    constexpr VkPipelineStageFlags2 kShaders = VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    constexpr VkPipelineStageFlags2 kLoop = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    VkImageMemoryBarrier2 bs[16];
    uint32_t nb = 0;
    const auto flush = [&] {
        if (!nb) return;
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.imageMemoryBarrierCount = nb;
        di.pImageMemoryBarriers = bs;
        ft::split_count(ft::kCntCmdBarrier);
        vkCmdPipelineBarrier2(f.cb, &di);
        nb = 0;
    };
    for (size_t i = 0; i < n; ++i) {
        TexGpu* g = tex_or_null(ts[i]);
        if (!g) continue;
        if (nb == 16) flush();
        VkImageMemoryBarrier2& b = bs[nb++];
        b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.oldLayout = g->layout;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = g->img.image;
        b.subresourceRange = {g->aspect, 0, g->levels, 0, g->type == VK_IMAGE_TYPE_3D ? VK_REMAINING_ARRAY_LAYERS : g->layers};
        if (enter) {   // after every earlier use of the image: its writes made available, its reads done
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.dstStageMask = kCopy;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            switch (g->layout) {
                case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                    b.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
                    b.srcStageMask = kLoop;
                    b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_UNDEFINED:
                    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.srcAccessMask = VK_ACCESS_2_NONE;
                    break;
                default:
                    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                    break;
            }
            bump_gen(*g, -1);   // the copies write the image: as move_layout's change to GENERAL did before them
        } else {       // after the copies, before the next use
            b.newLayout = to == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : to;
            b.srcStageMask = kCopy;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            switch (b.newLayout) {
                case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
                    b.dstStageMask = kShaders;
                    b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                    b.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
                    b.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT:
                    b.dstStageMask = kLoop;
                    b.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
                    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
                    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                    b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    break;
                default:
                    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                    break;
            }
        }
        g->layout = b.newLayout;
    }
    flush();
}

bool tex_current_on_gpu(Texture* t) {
    const TexGpu* g = (t && t->gpu && !t->gpu->failed) ? t->gpu : nullptr;
    return g && !t->cpu_dirty.load() && !g->streamed && (g->gpu_written || g->uploaded);
}

bool tex_has_feedback_loop(Texture* t) {
    const TexGpu* g = (t && t->gpu && !t->gpu->failed) ? t->gpu : nullptr;
    return g && (g->usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) != 0;
}

// The image remade with more usage (and create flags): same shape, format and scale, every level and layer copied over, the old image
// and its views destroyed once the GPU is done with them. False (the old image kept) when the GPU refuses the combination.
static bool remake_with_usage(Texture* t, TexGpu* g, Frame& f, VkImageUsageFlags nu, VkImageCreateFlags nf, const char* what) {
    Shape s = shape_of(*t);
    s.base = g->base;
    s.levels = g->levels;
    if (g_tex_touch_hook) g_tex_touch_hook(f, g, VK_IMAGE_LAYOUT_UNDEFINED);   // [nvn] clear_carry: a carried clear of the image goes first
    gfx::Image ni;
    std::string err;
    if (!device().image_supported(make_desc(s, g->format, nu, nf), &err) || device().create_image(make_desc(s, g->format, nu, nf), &ni, &err) != VK_SUCCESS) {
        NXLOG_W(kTag, "texture %u (%s %ux%u): not remade with %s usage (%s)", t->id, g->fmt ? g->fmt->name : "?", g->base.width, g->base.height, what, err.c_str());
        return false;
    }
    static int logged = 0;
    if (logged++ < 40)
        NXLOG_I(kTag, "texture %u: %s %ux%u (%u levels) remade with %s usage", t->id, g->fmt ? g->fmt->name : "?", g->base.width, g->base.height, g->levels, what);
    VkImageLayout nl = VK_IMAGE_LAYOUT_UNDEFINED;
    if (g->layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        move_layout(f, *g, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        image_barrier(f.cb, ni.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, g->aspect, 0, g->levels, 0, g->layers);
        std::vector<VkImageCopy> regions;
        for (uint32_t l = 0; l < g->levels; ++l) {
            VkImageCopy r = {};
            r.srcSubresource = {g->aspect, l, 0, g->layers};
            r.dstSubresource = {g->aspect, l, 0, g->layers};
            r.extent = level_extent(g->base, l);
            regions.push_back(r);
        }
        vkCmdCopyImage(f.cb, g->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ni.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()),
                       regions.data());
        nl = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    }
    gfx::Image old = g->img;
    std::vector<VkImageView> views;
    g->views.clear_with([&](VkImageView v) { views.push_back(v); });
    g_bind_gen.fetch_add(1, std::memory_order_relaxed);   // the views of the old image go (set_reuse memos must not outlive them)
    defer_destroy([old, views]() mutable {
        for (VkImageView v : views) { vkDestroyImageView(vkdev(), v, nullptr); vk_gauge_image_views().sub(1); }
        device().destroy_image(old);
    });
    g->img = ni;
    g->layout = nl;
    g->usage = nu;
    g->cflags = nf;
    bump_gen(*g, -1);
    return true;
}

// Only images that show a feedback draw get the usage: on some GPUs it costs the colour compression of the image (RADV turns DCC off for
// feedback loop images on older chips), so it is not given to every render target at creation.
bool tex_enable_feedback_loop(Texture* t, Frame& f) {
    TexGpu* g = tex_or_null(t);
    if (!g) return false;
    if (g->usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT) return true;
    if (g->fb_loop_tried) return false;
    g->fb_loop_tried = true;
    if (!device().features().attachment_feedback_loop || g->sparse || g->depth || shape_of(*t).samples > 1 || g->type != VK_IMAGE_TYPE_2D ||
        !(g->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || !(g->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        return false;
    return remake_with_usage(t, g, f, g->usage | VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT, g->cflags, "feedback loop");
}

// [gfx] storage_lazy: a 2D colour image gets storage usage only when a shader first binds it as a
// storage image (most never are). Storage usage costs the framebuffer compression of the image on Mali (AFBC) and on other GPUs.
bool tex_enable_storage(Texture* t, Frame& f) {
    TexGpu* g = tex_or_null(t);
    if (!g) return false;
    if (g->usage & VK_IMAGE_USAGE_STORAGE_BIT) return true;
    if (!g->storage_lazy) return false;
    g->storage_lazy = false;   // one try
    VkImageCreateFlags nf = g->cflags;
    const VkFormat unorm = is_srgb(g->format) ? srgb_partner(g->format) : VK_FORMAT_UNDEFINED;
    if (unorm != VK_FORMAT_UNDEFINED) nf |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;   // an sRGB image is stored to through its UNORM view
    return remake_with_usage(t, g, f, g->usage | VK_IMAGE_USAGE_STORAGE_BIT, nf, "storage");
}

uint64_t tex_write_gen(Texture* t, uint32_t level) {
    TexGpu* g = (t && t->gpu && !t->gpu->failed) ? t->gpu : nullptr;
    return g ? g->wgen[std::min(level, kGenLevels - 1)] : 0;
}

void tex_mark_gpu_written(Texture* t, int level) {
    TexGpu* g = tex_or_null(t);
    if (!g) return;
    bump_gen(*g, level);
    g->gpu_written = true;
    t->cpu_dirty.store(false);                   // the GPU data is the newer one until the CPU writes again
}

VkImage tex_image(Texture* t) {
    TexGpu* g = tex_or_null(t);
    return g ? g->img.image : VK_NULL_HANDLE;
}

VkFormat tex_vk_format(Texture* t) {
    TexGpu* g = tex_or_null(t);
    return g ? g->format : VK_FORMAT_UNDEFINED;
}

bool tex_promoted(Texture* t) {
    TexGpu* g = tex_or_null(t);
    return g && g->promoted;
}

// ---- converting transfers: an image whose format is not the NVN one (an HDR-promoted target, a wider fallback) holds the same texels in
// another layout. A buffer copy addresses the buffer in the image's texel size, so a copy straight into or out of it reads or writes past
// the game's bytes (issue #76: RGBA16F for RGBA8 is twice the bytes, VK_ERROR_DEVICE_LOST on NVIDIA). These go through a transient image
// in the other format and a blit, which converts on the GPU. The transient images are made per transfer (rare) and freed after the frame.

namespace tex {
static bool format_has(VkFormat f, VkFormatFeatureFlags need) {
    VkFormatProperties fp = {};
    vkGetPhysicalDeviceFormatProperties(device().physical(), f, &fp);
    return (fp.optimalTilingFeatures & need) == need;
}

// A blit can convert between a and b: colour, not block compressed, not integer (a blit does not convert integers to or from floats).
static bool blit_convertible(VkFormat a, VkFormat b) {
    for (VkFormat f : {a, b})
        if (f == VK_FORMAT_UNDEFINED || is_block_format(f) || vk_format_is_integer(f)) return false;
    return true;
}

static bool make_transient(VkImageType type, VkFormat fmt, VkExtent3D e, uint32_t layers, gfx::Image* out, std::string* why) {
    gfx::ImageDesc d;
    d.type = type;
    d.format = fmt;
    d.width = e.width;
    d.height = e.height;
    d.depth = type == VK_IMAGE_TYPE_3D ? e.depth : 1;
    d.array_layers = type == VK_IMAGE_TYPE_3D ? 1 : layers;
    d.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    d.create_view = false;
    d.name = "nvn converting transfer";
    return device().create_image(d, out, why) == VK_SUCCESS;
}

static void free_transient(gfx::Image img) {
    defer_destroy([img]() mutable { device().destroy_image(img); });
}
}  // namespace tex

bool tex_copy_buffer_converted(Texture* t, Frame& f, VkBuffer buffer, const VkBufferImageCopy& c, bool to_texture, const char** why) {
    TexGpu* g = tex_or_null(t);
    *why = nullptr;
    if (!g || !g->fmt) { *why = "no image"; return false; }
    const VkFormat nf = g->fmt->vk;
    if (g->depth || c.imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT) { *why = "depth/stencil"; return false; }
    if (!blit_convertible(g->format, nf)) { *why = "no blit between the formats"; return false; }
    if (shape_of(*t).samples > 1) { *why = "multisampled"; return false; }
    if (!(g->usage & (to_texture ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : VK_IMAGE_USAGE_TRANSFER_SRC_BIT))) { *why = "image lacks transfer usage"; return false; }
    // the texture blits to the transient (to a buffer) or from it (from a buffer); the transient is copied to or from the buffer
    const VkFormatFeatureFlags img_need = to_texture ? VK_FORMAT_FEATURE_BLIT_DST_BIT : VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    const VkFormatFeatureFlags tmp_need = to_texture ? (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT)
                                                     : (VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT);
    if (!format_has(g->format, img_need) || !format_has(nf, tmp_need)) { *why = "format lacks blit support"; return false; }
    const uint32_t layers = c.imageSubresource.layerCount;
    if (!c.imageExtent.width || !c.imageExtent.height || !c.imageExtent.depth || !layers) { *why = "empty region"; return false; }

    // the region in the image: the NVN texels times the image's scale, clipped to the level
    const VkExtent3D le = level_extent(g->base, c.imageSubresource.mipLevel);
    const float sc = g->scale;
    const auto scaled = [sc](int32_t v, uint32_t lim) { return std::clamp<int32_t>(static_cast<int32_t>(std::lround(v * sc)), 0, static_cast<int32_t>(lim)); };
    const int32_t w = static_cast<int32_t>(c.imageExtent.width), h = static_cast<int32_t>(c.imageExtent.height), dp = static_cast<int32_t>(c.imageExtent.depth);
    VkOffset3D i0 = {scaled(c.imageOffset.x, le.width), scaled(c.imageOffset.y, le.height), c.imageOffset.z};
    VkOffset3D i1 = {scaled(c.imageOffset.x + w, le.width), scaled(c.imageOffset.y + h, le.height), c.imageOffset.z + dp};
    VkOffset3D t1 = {w, h, dp};
    if (g->type != VK_IMAGE_TYPE_3D) { i0.z = 0; i1.z = 1; t1.z = 1; }
    if (i1.x <= i0.x || i1.y <= i0.y) { *why = "region outside the image"; return false; }

    gfx::Image tmp;
    std::string err;
    if (!make_transient(g->type, nf, c.imageExtent, layers, &tmp, &err)) {
        static int logged = 0;
        if (logged++ < 5) NXLOG_W(kTag, "texture %u: no transient %ux%u image for a converting copy: %s", t->id, c.imageExtent.width, c.imageExtent.height, err.c_str());
        *why = "transient image refused";
        return false;
    }
    const VkImageSubresourceLayers ts = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
    VkBufferImageCopy tc = c;
    tc.imageSubresource = ts;
    tc.imageOffset = {0, 0, 0};
    // same size: nearest (an exact conversion); a scaled image: linear when the blit's source format filters
    const bool same_size = i1.x - i0.x == w && i1.y - i0.y == h;
    const VkFilter filter = !same_size && format_has(to_texture ? nf : g->format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    VkImageBlit b = {};
    image_barrier(f.cb, tmp.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers);
    if (to_texture) {
        vkCmdCopyBufferToImage(f.cb, buffer, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &tc);
        image_barrier(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers);
        b.srcSubresource = ts;
        b.srcOffsets[1] = t1;
        b.dstSubresource = c.imageSubresource;
        b.dstOffsets[0] = i0;
        b.dstOffsets[1] = i1;
        vkCmdBlitImage(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g->img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, filter);
    } else {
        b.srcSubresource = c.imageSubresource;
        b.srcOffsets[0] = i0;
        b.srcOffsets[1] = i1;
        b.dstSubresource = ts;
        b.dstOffsets[1] = t1;
        vkCmdBlitImage(f.cb, g->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, filter);
        image_barrier(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers);
        vkCmdCopyImageToBuffer(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &tc);
    }
    free_transient(tmp);
    static int logged = 0;
    if (logged++ < 20)
        NXLOG_I(kTag, "texture %u: copy %s %s %ux%u (level %u, %u layer(s)) converted through a %s blit (image format %d)", t->id, to_texture ? "buffer ->" : "-> buffer",
                g->fmt->name, c.imageExtent.width, c.imageExtent.height, c.imageSubresource.mipLevel, layers, g->promoted ? "HDR float16" : "fallback",
                static_cast<int>(g->format));
    return true;
}

bool tex_resolve_converted(Texture* s, Texture* d, Frame& f, const VkImageResolve& r, const char** why) {
    TexGpu *gs = tex_or_null(s), *gd = tex_or_null(d);
    *why = nullptr;
    if (!gs || !gd) { *why = "no image"; return false; }
    if (gs->depth || gd->depth) { *why = "depth/stencil"; return false; }
    if (!blit_convertible(gs->format, gd->format)) { *why = "no blit between the formats"; return false; }
    if (shape_of(*d).samples > 1) { *why = "multisampled destination"; return false; }
    if (!(gd->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) { *why = "destination lacks transfer usage"; return false; }
    // s resolves into a transient of its own format (a resolve destination needs the colour attachment feature), blitted into d
    if (!format_has(gs->format, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !format_has(gd->format, VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        *why = "format lacks blit support";
        return false;
    }
    if (!r.extent.width || !r.extent.height) { *why = "empty region"; return false; }
    gfx::Image tmp;
    std::string err;
    if (!make_transient(VK_IMAGE_TYPE_2D, gs->format, r.extent, 1, &tmp, &err)) {
        static int logged = 0;
        if (logged++ < 5) NXLOG_W(kTag, "texture %u: no transient %ux%u image for a converting resolve: %s", d->id, r.extent.width, r.extent.height, err.c_str());
        *why = "transient image refused";
        return false;
    }
    const VkImageSubresourceLayers ts = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageResolve tr = r;
    tr.dstSubresource = ts;
    tr.dstOffset = {0, 0, 0};
    image_barrier(f.cb, tmp.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);
    vkCmdResolveImage(f.cb, gs->img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &tr);
    image_barrier(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1);
    VkImageBlit b = {};
    b.srcSubresource = ts;
    b.srcOffsets[1] = {static_cast<int32_t>(r.extent.width), static_cast<int32_t>(r.extent.height), 1};
    b.dstSubresource = r.dstSubresource;
    b.dstOffsets[0] = r.dstOffset;
    b.dstOffsets[1] = {r.dstOffset.x + static_cast<int32_t>(r.extent.width), r.dstOffset.y + static_cast<int32_t>(r.extent.height), r.dstOffset.z + 1};
    vkCmdBlitImage(f.cb, tmp.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, gd->img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_NEAREST);
    free_transient(tmp);
    static int logged = 0;
    if (logged++ < 20)
        NXLOG_I(kTag, "texture %u: downsample of texture %u (%ux%u) converted through a %s blit (format %d -> %d)", d->id, s->id, r.extent.width, r.extent.height,
                gd->promoted ? "HDR float16" : "fallback", static_cast<int>(gs->format), static_cast<int>(gd->format));
    return true;
}

VkImageAspectFlags tex_aspect(Texture* t) {
    TexGpu* g = tex_or_null(t);
    return g ? g->aspect : VK_IMAGE_ASPECT_COLOR_BIT;
}

VkExtent3D tex_extent(Texture* t, uint32_t level) { return level_extent(shape_of(*t).base, level); }

uint32_t tex_levels(Texture* t) { return t->levels; }

uint32_t tex_layers(Texture* t) { return t->layers; }

bool tex_is_depth(Texture* t) { return t->fmt && t->fmt->aspect != kAspectColor; }

void tex_destroy(TexGpu* g) {
    if (!g) return;
    if (--g->refs > 0) return;   // another texture object over the same storage still uses the image
    {
        std::lock_guard<std::mutex> lk(g_live_mu);
        if (!g_live_set.erase(g)) return;   // already destroyed by tex_shutdown
    }
    g_gauge_textures_live.sub(1);
    g->views.clear_with([](VkImageView v) { vkDestroyImageView(vkdev(), v, nullptr); vk_gauge_image_views().sub(1); });
    if (g->twin_view) vkDestroyImageView(vkdev(), g->twin_view, nullptr);
    if (g->twin) device().destroy_image(g->twin);
    if (g->img) g_live_images.fetch_sub(1);
    device().destroy_image(g->img);
    if (g->rb) device().destroy_buffer(g->rb);   // download_texture's buffer: tex_destroy runs once the GPU is done with the image
    if (g->sparse) {
        for (VkDeviceMemory m : g->sparse->chunks) vkFreeMemory(vkdev(), m, nullptr);
        delete g->sparse;
    }
    delete g;
}

TexStats tex_stats() {
    TexStats s;
    s.images = g_live_images.load();
    s.uploads = counters().texture_uploads.load();
    s.upload_bytes = counters().texture_upload_bytes.load();
    s.transcodes = counters().bc7_transcodes.load();
    s.failed = counters().textures_failed.load();
    return s;
}

// Frees every cached object this module made (samplers, dummy views and images). Render thread, device idle, no texture alive:
// called by the tests before shutdown_for_test (the back end's teardown does not call it yet).
void tex_shutdown() {
    texup::shutdown();                // the cache upgrade threads stop (their work is dropped, never half written)
    texprep::release_staging();       // upload buffers of finished background results belong to the device that is going away
    std::vector<TexGpu*> left;
    {
        std::lock_guard<std::mutex> lk(g_live_mu);
        left.assign(g_live_set.begin(), g_live_set.end());
    }
    // Textures that are still alive (the game never finalized them, or a test left them behind) keep their place in the registry. They
    // must not keep a pointer to the image object that is about to be freed: texture_registry_find_alias would hand it to the next texture
    // made over the same memory, and that texture would use freed memory (a barrier on VK_NULL_HANDLE, or a crash).
    texture_registry_detach_gpu();
    for (TexGpu* g : left) { g->refs = 1; tex_destroy(g); }
    for (auto& kv : g_sh.samplers)
        for (auto& e : kv.second) { vkDestroySampler(vkdev(), e.second, nullptr); vk_gauge_samplers().sub(1); }
    g_sh.samplers.clear();
    if (g_sh.dummy_sampler != VK_NULL_HANDLE) { vkDestroySampler(vkdev(), g_sh.dummy_sampler, nullptr); vk_gauge_samplers().sub(1); }
    for (auto& kv : g_sh.storage) {
        if (kv.second.view != VK_NULL_HANDLE) { vkDestroyImageView(vkdev(), kv.second.view, nullptr); vk_gauge_image_views().sub(1); }
        device().destroy_image(kv.second.img);
    }
    for (auto& kv : g_sh.sized) {
        if (kv.second.view != VK_NULL_HANDLE) { vkDestroyImageView(vkdev(), kv.second.view, nullptr); vk_gauge_image_views().sub(1); }
        device().destroy_image(kv.second.img);
    }
    for (Dummy* set : {g_sh.color, g_sh.depth, g_sh.dcmp[0], g_sh.dcmp[1], g_sh.dcmp[2], g_sh.dcmp[3], g_sh.dcmp[4], g_sh.dcmp[5], g_sh.dcmp[6], g_sh.dcmp[7]}) {
        for (int i = 0; i < 6; ++i) {
            if (set[i].view != VK_NULL_HANDLE) { vkDestroyImageView(vkdev(), set[i].view, nullptr); vk_gauge_image_views().sub(1); }
            device().destroy_image(set[i].img);
        }
    }
    g_sh = Shared();
}

void mark_texture_cpu_dirty(Texture* t) {
    if (!t) return;
    texprep::on_flushed(t);        // before the flag: a reader that sees the flag also sees the new generation
    t->cpu_dirty.store(true);
}

void texture_bound(Texture* t) { texprep::on_bound(t); }
void texture_registered(Texture* t) { texprep::on_registered(t); }

std::string tex_config_summary() {
    if (!active()) return "nvn tex config: backend inactive\n";
    const gfx::DeviceFeatures& ft = device().features();
    const int64_t tcap = std::clamp<int64_t>(config_get_int("gfx", "texture_cap", 0), 0, 4);
    const int64_t tcap_min = std::max<int64_t>(1, config_get_int("gfx", "texture_cap_min_px", 1024));
    const bool bc_small = config_get_bool("gfx", "bc_decode_small", false);
    const std::string bc7_dir = config_get_str("nvn", "bc7_cache", "bc7_cache");
    std::error_code ec;
    const bool bc7_exists = !bc7_dir.empty() && std::filesystem::exists(bc7_dir, ec);
    const texprep::Stats tp = texprep::stats();
    const float rs = g_render_scale.load(std::memory_order_relaxed);
    const float ui = g_ui_native_active.load(std::memory_order_relaxed);
    const float sh = gfx::tuning().shadow_map_scale.load(std::memory_order_relaxed);
    char b[512];
    std::snprintf(b, sizeof b,
                  "nvn tex backend: gpu_comp(BC=%d ASTC=%d ETC2=%d) astc_quality=%s bc_decode_small=%d texture_cap=%lld(min=%lldpx) "
                  "capped=%u(%.1fMiB) render_scale=%.3f ui_native=%.3f(mc12_cap=%d) shadow_scale=%.2f bc7_cache=\"%s\"(exists=%d) "
                  "gpu_images=%llu failed=%llu uploads=%llu(%.1fMiB) bc7_tc=%llu; "
                  "texprep(sched=%llu hits=%llu fail=%llu crash=%llu over_budget=%llu evict=%llu)\n",
                  ft.bc ? 1 : 0, ft.astc_ldr ? 1 : 0, ft.etc2 ? 1 : 0, astc_quality_name(astc_quality()), bc_small ? 1 : 0,
                  static_cast<long long>(tcap), static_cast<long long>(tcap_min),
                  g_cap_count.load(std::memory_order_relaxed),
                  static_cast<double>(g_cap_saved.load(std::memory_order_relaxed)) / (1 << 20),
                  static_cast<double>(rs), static_cast<double>(ui),
                  g_ui_native_mc12_capped.load(std::memory_order_relaxed) ? 1 : 0,
                  static_cast<double>(sh), bc7_dir.c_str(), bc7_exists ? 1 : 0,
                  static_cast<unsigned long long>(g_live_images.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(counters().textures_failed.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(counters().texture_uploads.load(std::memory_order_relaxed)),
                  static_cast<double>(counters().texture_upload_bytes.load(std::memory_order_relaxed)) / (1 << 20),
                  static_cast<unsigned long long>(counters().bc7_transcodes.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(tp.scheduled), static_cast<unsigned long long>(tp.hits),
                  static_cast<unsigned long long>(tp.failed), static_cast<unsigned long long>(tp.crashes),
                  static_cast<unsigned long long>(tp.skipped_budget), static_cast<unsigned long long>(tp.evicted));
    return b;
}

}  // namespace gpu
}  // namespace nxrt::nvn::be
