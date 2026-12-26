// SPDX-License-Identifier: GPL-3.0-or-later
// Game layer, the graphics memory pools for render sizes above the console's (pkp_gfx_heap.h). Addresses are offsets in `main` of the
// 2.0.1 update; the sites are in recomp/games/pkp/main.sites.
//
// The game's graphics init (0x1793db0, x1 = a config) creates its NVN memory pools from a fixed config that 0x112ec80 builds on its stack
// and passes at 0x112f008 (x1 = sp+8): the general pool (flags 0x22) u64 at sp+0x40 = 0x14c00000 (332 MiB), the render-target pool
// (flags 0xa2) at sp+0xa0 = 0xdac00000 (3500 MiB), the shader pool at sp+0xd0. Pool storage comes from a game heap whose size the
// memory-config callback 0x112fae4 sets: u64 0x137c07008 at [x3+0x48] (exactly the five pools, 332 + 3500 + 256 + 500 + 400 MiB, plus
// 0x7008) before it branches on at 0x112fb08 (x3 still the struct). Per-pixel buffers of the render size live in the general pool (at 3840x2160
// twelve 1D buffers of 0x40bf00 x 4 B, among others): with play mode's targets about 3800x2140 and up it was ~1 MB short, an allocation failed, the game backed
// out of its init and its teardown unmounted "save" twice (svcBreak, fs 2002-6905; fork #49).
// High-water marks at boot (render size: general / RT): 1920x1080 223.7 / 937.6 MiB, 2560x1440 262.9 / 1179.3, 3712x2088 330.6 / 1788.8:
// the general pool grows ~17-24 B per pixel, the RT pool ~150. Start-up is all those marks cover: the first world load (after the loading
// jumping loading screen) needs more of both pools, by an amount nobody has measured. With the first plan (general +28 B per pixel, the RT
// pool grown only past 937.6 MiB + 160 B per extra pixel + 1 GiB, so left at 3500 MiB at 4K) a 3840x2160 render size started up, then the
// world load never finished (#164: a 1920x1080 window at 200%) or crashed on a null pointer right after its first world frame (#119: a 4K
// window; the general pool already past 384 of its 499 MiB). 2560x1440 runs, and a window on a 4K monitor renders a little below
// 3840x2160 (its client area is smaller), so it runs too. Neither log tells which pool ran out, so both now grow with margin:
//   general  +56 B per pixel above 1920x1080 (twice the start-up rate: +332 MiB at 4K);
//   RT       +160 B per pixel, so it keeps the console's headroom above start-up, up to the 4 GiB cap (+595 MiB at 4K).
// The arena grows by the sum (a pool grown alone fails its storage allocation): +928 MiB at 4K, within the +937 MiB that the clamped 8K
// size used before (larger sizes now need more: untested). At 1920x1080 and below nothing is hooked. Pools stay under 4 GiB (the suballocator may keep 32-bit offsets): a
// render size whose start-up RT use plus 1 GiB would not fit is clamped to the largest that fits.
// Game targets are also held to 3840x2160 pixels, the largest size known to load the world. Above it the start-up rate no longer holds:
// a 4K window at 133% (5088x2862) and at 200% (clamped to 5312x2988) both filled the 4095 MiB RT pool to 99% on the title screen (the
// estimate was ~2.7 GiB), and the world load then waited on the loading screen for good. Larger render scales are clamped to the
// same pixel count (the back end still scales the picture to the window).
#include "render/pkp_gfx_heap.h"
#include "core/pkp_game_version.h"
#include "core/pkp_guest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "nxrt/config.h"
#include "nxrt/hooks.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "nxrt/svc.h"
#include "play_display.h"

namespace nxrt::games::pkp {

namespace {

constexpr const char* kTag = "pkp";

constexpr uint64_t kPassConfig = M(0x12754d8);     // mid: 0x112ec80 calling the graphics init 0x1793db0 (x1 = sp+8, the config)
constexpr uint64_t kArenaConfig = M(0x1275fd8);    // mid: the memory-config callback 0x112fae4 branching on (x3 = the struct)
constexpr uint64_t kGeneralOff = 0x40, kRtOff = 0xa0, kShaderOff = 0xd0;   // from sp at kPassConfig
constexpr uint64_t kArenaOff = 0x48;                    // from x3 at kArenaConfig

constexpr uint64_t kMiB = 1ull << 20;
// The game sets its heap to the told memory less this (3.0.0, every SetHeapSize log line on a phone; 2.0.1a: the same line shows it)
constexpr uint64_t kGameHeapKept = 144 * kMiB;
// 3.0.0 grew the render-target pool to 3700 MiB (`mov w9, #0xe7400000` at 0x1275400) and the arena by the same 200 MiB
// (0x144407008 at 0x1275fb4..0x1275fcc); the general pool is unchanged.
constexpr uint64_t kGeneralPool = 0x14c00000ull, kRtPool = V300(0xe7400000ull, 0xdac00000ull), kArena = V300(0x144407008ull, 0x137c07008ull);
constexpr uint64_t kPoolCap = 0xfff00000ull;
constexpr int64_t kConsolePixels = 1920ll * 1080;
constexpr int64_t kMaxPixels = 3840ll * 2160;       // the largest game target size known to load the world (see the top of this file)
constexpr uint64_t kGeneralPerPixel = 56;
constexpr uint64_t kRtPerPixel = 160, kRtAt1080 = 9376ull * kMiB / 10, kRtMargin = 1024 * kMiB;
// Guarded Mali-G720-Immortalis MC12 headroom (#1478): give both NVN pools generous tail/fragmentation margin (general +256 MiB,
// RT up to the 4095 MiB 32-bit-safe cap) and raise told memory to at least 11 GiB (matching Switch 2 desktop CPU heap headroom).
// Opt-out via [memory] mc12_memory_headroom = false.
constexpr uint64_t kMc12ExtraGeneral = 256 * kMiB;
constexpr uint64_t kMc12ToldMin = 11264 * kMiB;

bool mc12_memory_headroom_on() {
    return play::mc12_device() && config_get_bool("memory", "mc12_memory_headroom", true);
}

uint64_t round_up_mib(uint64_t v) { return (v + kMiB - 1) / kMiB * kMiB; }

GfxHeapPlan plan_for(int w, int h) {
    GfxHeapPlan p;
    p.w = w;
    p.h = h;
    const uint64_t dpx = static_cast<uint64_t>(std::max<int64_t>(0, static_cast<int64_t>(w) * h - kConsolePixels));
    p.extra_general = round_up_mib(kGeneralPerPixel * dpx);
    // the console's headroom kept (3500 MiB + the extra targets), up to the cap; never less than start-up use + 1 GiB (fits() checks that)
    const uint64_t rt_want = std::min(kRtPool + round_up_mib(kRtPerPixel * dpx), kPoolCap);
    const uint64_t rt_need = round_up_mib(kRtAt1080 + kRtPerPixel * dpx + kRtMargin);
    uint64_t rt = std::max(rt_want, rt_need);
    if (mc12_memory_headroom_on()) {
        p.extra_general = std::min(p.extra_general + kMc12ExtraGeneral, kPoolCap - kGeneralPool);
        rt = std::max(rt, kPoolCap);
    }
    p.extra_rt = rt > kRtPool ? rt - kRtPool : 0;
    p.general = kGeneralPool + p.extra_general;
    p.rt = kRtPool + p.extra_rt;
    p.arena = kArena + p.extra_general + p.extra_rt;
    return p;
}

bool fits(const GfxHeapPlan& p) {
    return p.general <= kPoolCap && p.rt <= kPoolCap && static_cast<int64_t>(p.w) * p.h <= kMaxPixels;
}

struct Heap {
    GfxHeapPlan plan;                           // fixed before the guest boots; both hooks read it
    bool pools_patched = false;
    std::atomic<bool> warned_cfg{false}, warned_arena{false};
    std::atomic<uint64_t> cfg_calls{0}, arena_calls{0};
    std::mutex snap_mu;
    bool have_regions = false;
    uint64_t regions_struct = 0;
    std::array<std::pair<uint64_t, uint64_t>, 5> regions{};   // {size, align}
    uint64_t cfg_general = 0, cfg_rt = 0, cfg_shader = 0;
};
Heap& heap() {
    static Heap h;
    return h;
}

using guest::rd;
using guest::wr;

void capture_regions(uint64_t x3) {
    Heap& hp = heap();
    if (!x3 || !mem::is_mapped(x3, 5 * 0x18)) return;
    std::lock_guard<std::mutex> lk(hp.snap_mu);
    hp.regions_struct = x3;
    for (uint64_t i = 0; i < 5; ++i) {
        const uint64_t r = x3 + i * 0x18;
        hp.regions[static_cast<size_t>(i)] = {rd<uint64_t>(r), rd<uint64_t>(r + 8)};
    }
    hp.have_regions = true;
}

int hook_arena_observe(::Ctx* c, uint64_t, void*) {
    Heap& hp = heap();
    if (hp.arena_calls.fetch_add(1) == 0 && c->x[3]) {
        capture_regions(c->x[3]);
        for (uint64_t i = 0; i < 5; ++i) {
            const uint64_t r = c->x[3] + i * 0x18;
            if (!mem::is_mapped(r, 16)) break;
            NXLOG_I(kTag, "graphics arena (unhooked): region %llu: %llu MiB (0x%llx), alignment 0x%llx",
                    static_cast<unsigned long long>(i), static_cast<unsigned long long>(rd<uint64_t>(r) >> 20),
                    static_cast<unsigned long long>(rd<uint64_t>(r)), static_cast<unsigned long long>(rd<uint64_t>(r + 8)));
        }
    }
    return 0;
}

int hook_pass_config(::Ctx* c, uint64_t, void*) {
    Heap& hp = heap();
    const uint64_t sp = c->x[31];
    if (!mem::is_mapped(sp + kGeneralOff, kRtOff - kGeneralOff + 8)) return 0;
    const uint64_t g = rd<uint64_t>(sp + kGeneralOff), rt = rd<uint64_t>(sp + kRtOff);
    if (g != kGeneralPool || rt != kRtPool) {
        if (!hp.warned_cfg.exchange(true))
            NXLOG_W(kTag, "graphics pools: unexpected config (general 0x%llx, render targets 0x%llx), left alone", static_cast<unsigned long long>(g),
                    static_cast<unsigned long long>(rt));
        return 0;
    }
    wr<uint64_t>(sp + kGeneralOff, hp.plan.general);
    wr<uint64_t>(sp + kRtOff, hp.plan.rt);
    if (hp.cfg_calls.fetch_add(1) == 0) {
        const uint64_t sh = mem::is_mapped(sp + kShaderOff, 8) ? rd<uint64_t>(sp + kShaderOff) : 0;
        {
            std::lock_guard<std::mutex> lk(hp.snap_mu);
            hp.cfg_general = hp.plan.general;
            hp.cfg_rt = hp.plan.rt;
            hp.cfg_shader = sh;
        }
        NXLOG_I(kTag, "graphics pools: general %llu MiB, render targets %llu MiB (shader slot %llu MiB)",
                static_cast<unsigned long long>(hp.plan.general / kMiB),
                static_cast<unsigned long long>(hp.plan.rt / kMiB), static_cast<unsigned long long>(sh / kMiB));
    }
    return 0;
}

int hook_arena_config(::Ctx* c, uint64_t, void*) {
    Heap& hp = heap();
    const uint64_t a = c->x[3] + kArenaOff;
    if (!c->x[3] || !mem::is_mapped(a, 8)) return 0;
    const uint64_t v = rd<uint64_t>(a);
    if (v != kArena) {
        if (!hp.warned_arena.exchange(true))
            NXLOG_W(kTag, "graphics arena: unexpected size 0x%llx, left alone", static_cast<unsigned long long>(v));
        return 0;
    }
    wr<uint64_t>(a, hp.plan.arena);
    if (hp.arena_calls.fetch_add(1) == 0)   // #1289: the game's init fails when the arena does not fit the heap it set from the told memory
        NXLOG_I(kTag, "graphics arena: 0x%llx bytes (game heap %llu MiB, told memory %llu MiB)", static_cast<unsigned long long>(hp.plan.arena),
                static_cast<unsigned long long>(svc_current_heap_size() >> 20), static_cast<unsigned long long>(svc_total_memory() >> 20));
    if (hp.arena_calls.load() == 1) {   // the five regions main+0x249600 allocates in turn (size, alignment at +0x18 steps); the first that fails ends init
        capture_regions(c->x[3]);
        for (uint64_t i = 0; i < 5; ++i) {
            const uint64_t r = c->x[3] + i * 0x18;
            if (!mem::is_mapped(r, 16)) break;
            NXLOG_I(kTag, "graphics arena: region %llu: %llu MiB (0x%llx), alignment 0x%llx", static_cast<unsigned long long>(i),
                    static_cast<unsigned long long>(rd<uint64_t>(r) >> 20), static_cast<unsigned long long>(rd<uint64_t>(r)),
                    static_cast<unsigned long long>(rd<uint64_t>(r + 8)));
        }
    }
    return 0;
}

}  // namespace

GfxHeapPlan gfx_heap_plan(int w, int h) {
    GfxHeapPlan p = plan_for(w, h);
    if (fits(p) || w <= 0 || h <= 0) return p;
    // the largest size of the same shape that fits: a 16:9 size in whole 32x18 steps (as pick_size makes them), any other in even sides
    const bool s169 = static_cast<int64_t>(w) * 9 == static_cast<int64_t>(h) * 16 && h % 18 == 0;
    const int step = s169 ? 18 : 2;
    for (int ch = h / step * step; ch >= step; ch -= step) {
        const int cw = s169 ? ch * 16 / 9 : static_cast<int>(std::lround(static_cast<double>(ch) * w / h)) & ~1;
        GfxHeapPlan q = plan_for(cw, ch);
        if (fits(q)) {
            q.clamped = true;
            return q;
        }
    }
    return plan_for(1920, 1080);   // not reached: any shape at 1080 lines fits
}

void gfx_heap_install(uint64_t base, const GfxHeapPlan& plan, HookSet& hooks) {
    Heap& hp = heap();
    hp.plan = plan;
    if (plan.extra_general == 0 && plan.extra_rt == 0) {
        hp.pools_patched = false;
        hooks.add_mid(base + kArenaConfig, &hook_arena_observe);   // read-only: captures the 5 regions for failure diagnostics
        NXLOG_I(kTag, "graphics pools: the console's (game targets %dx%d), not hooked", plan.w, plan.h);
        return;
    }
    hp.pools_patched = true;
    hooks.add_mid(base + kPassConfig, &hook_pass_config);
    hooks.add_mid(base + kArenaConfig, &hook_arena_config);
    // #1289: the arena comes out of the heap the game sets from the told memory; a told memory sized for the console's arena
    // (phones' app_memory_mb) left the init's last region short and the game quit at boot, so the told memory grows with the arena.
    // The game sets its heap to the told memory less kGameHeapKept, and SetHeapSize fails past the heap section: the growth stops there
    // (an app_memory_mb raised by hand, the #1289 workaround, keeps booting as before).
    const uint64_t told = svc_total_memory(), section = mem::heap_planned(), grow = plan.extra_general + plan.extra_rt;
    const uint64_t room = !section ? grow : section + kGameHeapKept > told ? section + kGameHeapKept - told : 0;
    const bool mc12_headroom = mc12_memory_headroom_on();
    uint64_t want_add = grow;
    if (mc12_headroom && kMc12ToldMin > told) want_add = std::max(want_add, kMc12ToldMin - told);
    if (want_add > room)
        NXLOG_W(kTag, "told memory: +%llu MiB of the +%llu MiB %s fit the %llu MiB heap section; raise [memory] heap_gb",
                static_cast<unsigned long long>(room / kMiB), static_cast<unsigned long long>(want_add / kMiB),
                mc12_headroom ? "wanted" : "the arena needs", static_cast<unsigned long long>(section / kMiB));
    const uint64_t added = std::min(want_add, room);
    svc_add_total_memory(added, mc12_headroom ? "the grown graphics arena + MC12 heap headroom" : "the grown graphics arena");
    if (mc12_headroom)
        NXLOG_I(kTag,
                "mc12_memory_headroom: told memory %llu MiB -> %llu MiB (+%llu MiB, section %llu MiB; "
                "general %llu MiB, render targets %llu MiB, arena %llu MiB; [memory] mc12_memory_headroom = false turns it off)",
                static_cast<unsigned long long>(told / kMiB), static_cast<unsigned long long>(svc_total_memory() / kMiB),
                static_cast<unsigned long long>(added / kMiB), static_cast<unsigned long long>(section / kMiB),
                static_cast<unsigned long long>(plan.general / kMiB), static_cast<unsigned long long>(plan.rt / kMiB),
                static_cast<unsigned long long>(plan.arena / kMiB));
    NXLOG_I(kTag, "graphics pools for %dx%d game targets: general +%llu MiB (%llu MiB), render targets +%llu MiB (%llu MiB), arena 0x%llx (+%llu MiB)",
            plan.w, plan.h, static_cast<unsigned long long>(plan.extra_general / kMiB), static_cast<unsigned long long>(plan.general / kMiB),
            static_cast<unsigned long long>(plan.extra_rt / kMiB), static_cast<unsigned long long>(plan.rt / kMiB),
            static_cast<unsigned long long>(plan.arena), static_cast<unsigned long long>((plan.extra_general + plan.extra_rt) / kMiB));
}

std::string gfx_arena_report() {
    Heap& hp = heap();
    std::unique_lock<std::mutex> lk(hp.snap_mu, std::try_to_lock);
    if (!lk.owns_lock()) return "guest arena: (busy)\n";
    std::string out;
    char b[256];
    std::snprintf(b, sizeof b,
                  "guest arena: targets=%dx%d pools_patched=%d (general=%lluM rt=%lluM shader=%lluM) cfg_calls=%llu arena_calls=%llu\n",
                  hp.plan.w, hp.plan.h, hp.pools_patched ? 1 : 0,
                  static_cast<unsigned long long>((hp.cfg_general ? hp.cfg_general : hp.plan.general) / kMiB),
                  static_cast<unsigned long long>((hp.cfg_rt ? hp.cfg_rt : hp.plan.rt) / kMiB),
                  static_cast<unsigned long long>(hp.cfg_shader / kMiB),
                  static_cast<unsigned long long>(hp.cfg_calls.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(hp.arena_calls.load(std::memory_order_relaxed)));
    out += b;
    if (hp.have_regions) {
        uint64_t sum = 0;
        for (size_t i = 0; i < 5; ++i) {
            sum += hp.regions[i].first;
            std::snprintf(b, sizeof b, "  region %zu: %llu MiB (0x%llx), align 0x%llx\n",
                          i, static_cast<unsigned long long>(hp.regions[i].first >> 20),
                          static_cast<unsigned long long>(hp.regions[i].first),
                          static_cast<unsigned long long>(hp.regions[i].second));
            out += b;
        }
        std::snprintf(b, sizeof b, "  regions total: %llu MiB (0x%llx), config struct @ 0x%llx\n",
                      static_cast<unsigned long long>(sum >> 20), static_cast<unsigned long long>(sum),
                      static_cast<unsigned long long>(hp.regions_struct));
        out += b;
    } else {
        out += "  (regions not yet captured)\n";
    }
    return out;
}

}  // namespace nxrt::games::pkp
