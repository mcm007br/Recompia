// SPDX-License-Identifier: GPL-3.0-or-later
// Guest/host object binding and the memory pool registry (GPU address -> pool).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>

#include "nxrt/config.h"
#include "nxrt/diag.h"
#include "nxrt/ftrace.h"
#include "nxrt/gauge.h"
#include "nxrt/log.h"
#include "nxrt/nvn_backend.h"
#include "nvn_core.h"

namespace nxrt::nvn::be {

void bind_guest(void* guest, Obj* obj) {
    GuestHeader* h = static_cast<GuestHeader*>(guest);
    Obj* old = (h->magic == kGuestMagic) ? h->host : nullptr;
    h->host = obj;
    h->kind = static_cast<uint32_t>(obj->kind);
    h->magic = kGuestMagic;
    if (old) old->unref();
}

void unbind_guest(void* guest) {
    GuestHeader* h = static_cast<GuestHeader*>(guest);
    Obj* old = (h->magic == kGuestMagic) ? h->host : nullptr;
    h->host = nullptr;
    h->magic = 0;
    h->kind = 0;
    if (old) old->unref();
}

namespace {
std::shared_mutex g_pool_mu;
std::map<uint64_t, MemoryPool*> g_pools;   // gpu_base -> pool
// Registry generation: bumped under the unique lock by every change of g_pools (pool_register, pool_unregister; a pool's gpu_base and
// size are set before it is registered and never change while it is, and nvnMemoryPoolMapVirtual remaps tiles inside a pool's range
// without touching it). The last-hit cache of pool_lookup is valid only for the generation it was filled under.
std::atomic<uint64_t> g_pool_gen{1};

// [nvn] pool_cache (default on): pool_lookup first checks the last two pools this thread found (a draw resolves 5-15 addresses, mostly
// in one or two pools) and takes the shared lock and walks the map only on a miss. thread_local: the render thread, the game threads
// and the texture preparation workers all look addresses up.
struct PoolCacheEntry { uint64_t gen = 0, lo = 0, hi = 0; MemoryPool* pool = nullptr; };
thread_local PoolCacheEntry t_pool_cache[2];
bool pool_cache_on() {
    static const bool on = [] {
        const bool v = nxrt::config_get_bool("nvn", "pool_cache", true);
        NXLOG_I("nvn", "pool_lookup last-hit cache %s ([nvn] pool_cache)", v ? "on" : "off");
        return v;
    }();
    return on;
}

// Gauge (nxrt/gauge.h). The callback takes g_pool_mu; it is removed before the map is destroyed.
struct PoolGauges {
    PoolGauges() {
        nxrt::gauge_register("nvn.pool_registry", [] {
            std::shared_lock<std::shared_mutex> lk(g_pool_mu);
            return static_cast<int64_t>(g_pools.size());
        });
    }
    ~PoolGauges() { nxrt::gauge_unregister("nvn.pool_registry"); }
};
PoolGauges g_pool_gauges;
}  // namespace

void pool_register(MemoryPool* p) {
    static const bool report_registered = (diag_add_report([] { return pool_fill_report(); }), true);   // freeze dump and crash report
    (void)report_registered;
    std::unique_lock<std::shared_mutex> lk(g_pool_mu);
    g_pools[p->gpu_base] = p;
    g_pool_gen.fetch_add(1, std::memory_order_release);
}

void pool_unregister(MemoryPool* p) {
    std::unique_lock<std::shared_mutex> lk(g_pool_mu);
    auto it = g_pools.find(p->gpu_base);
    if (it != g_pools.end() && it->second == p) g_pools.erase(it);
    g_pool_gen.fetch_add(1, std::memory_order_release);
}

// ---- pool fill ----------------------------------------------------------------------------------------------------------------
// A game that sizes its pools for the console runs them full at larger render sizes, and its suballocator then fails without a word
// (#119, #164: a 4K world load hung or crashed with nothing in the log). The highest placed end is a lower bound of what the pool needs;
// its timeline in the log shows which pool fills, and when.
namespace {
constexpr uint64_t kFillLogMin = 64ull << 20;                         // smaller pools (uniform rings and the like) are not logged
constexpr int kFillSteps[] = {50, 75, 90, 95, 99};

constexpr size_t kRecentPlaced = 16;
constexpr size_t kRecentFailed = 8;

struct RecentPlacement {
    const void* pool_base = nullptr;
    uint64_t pool_size = 0;
    uint32_t pool_flags = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t align = 0;
    uint32_t tid = 0;
    int w = 0, h = 0, depth = 0, levels = 0, layers = 0, format = 0;
    char kind[12] = {};
};

struct RecentFailure {
    const void* pool_base = nullptr;
    uint64_t pool_size = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t tid = 0;
    int w = 0, h = 0, format = 0;
    char api[28] = {};
    char why[56] = {};
};

std::mutex g_recent_mu;
std::array<RecentPlacement, kRecentPlaced> g_recent_placed{};
uint64_t g_recent_placed_seq = 0;
std::array<RecentFailure, kRecentFailed> g_recent_failed{};
uint64_t g_recent_failed_seq = 0;
std::atomic<uint64_t> g_nvn_fail_total{0};
std::atomic<int64_t> g_tex_pool_slots{0};
std::atomic<int64_t> g_tex_pool_handles{0};

void copy_cstr(char* dst, size_t cap, const char* src) {
    if (!cap) return;
    if (!src) { dst[0] = 0; return; }
    std::snprintf(dst, cap, "%s", src);
}
}  // namespace

void texture_pool_slots_add(int64_t delta) { g_tex_pool_slots.fetch_add(delta, std::memory_order_relaxed); }
void texture_pool_handles_add(int64_t delta) { g_tex_pool_handles.fetch_add(delta, std::memory_order_relaxed); }

void pool_note_failure(const char* api, const char* why, const void* pool_base, uint64_t pool_size, uint64_t offset,
                       uint64_t size, int w, int h, int format) {
    g_nvn_fail_total.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_recent_mu);
    RecentFailure& e = g_recent_failed[static_cast<size_t>(g_recent_failed_seq++ % kRecentFailed)];
    e.pool_base = pool_base;
    e.pool_size = pool_size;
    e.offset = offset;
    e.size = size;
    e.tid = static_cast<uint32_t>(GetCurrentThreadId());
    e.w = w;
    e.h = h;
    e.format = format;
    copy_cstr(e.api, sizeof e.api, api);
    copy_cstr(e.why, sizeof e.why, why);
}

void pool_note_placement(MemoryPool* p, uint64_t offset, uint64_t size, const char* kind, int w, int h, int format,
                         uint64_t align, int depth, int levels, int layers) {
    if (!p || p->is_virtual || !p->size) return;
    {
        std::lock_guard<std::mutex> lk(g_recent_mu);
        RecentPlacement& e = g_recent_placed[static_cast<size_t>(g_recent_placed_seq++ % kRecentPlaced)];
        e.pool_base = p->base;
        e.pool_size = p->size;
        e.pool_flags = static_cast<uint32_t>(p->flags);
        e.offset = offset;
        e.size = size;
        e.align = align;
        e.tid = static_cast<uint32_t>(GetCurrentThreadId());
        e.w = w;
        e.h = h;
        e.depth = depth;
        e.levels = levels;
        e.layers = layers;
        e.format = format;
        copy_cstr(e.kind, sizeof e.kind, kind ? kind : "?");
    }
    p->placed_count.fetch_add(1, std::memory_order_relaxed);
    const uint64_t end = offset + size;
    uint64_t cur = p->placed_end.load(std::memory_order_relaxed);
    while (end > cur && !p->placed_end.compare_exchange_weak(cur, end, std::memory_order_relaxed)) {}
    if (end <= cur || p->size < kFillLogMin) return;
    const double pct = 100.0 * static_cast<double>(end) / static_cast<double>(p->size);
    uint32_t bits = 0;
    for (size_t i = 0; i < sizeof kFillSteps / sizeof kFillSteps[0]; ++i)
        if (pct >= kFillSteps[i]) bits |= 1u << i;
    const uint32_t before = p->fill_logged.fetch_or(bits, std::memory_order_relaxed);
    if ((before | bits) == before) return;                                  // no new threshold (or another thread logged it)
    char what[64];
    if (w > 0) std::snprintf(what, sizeof what, "%s %dx%d format %d", kind ? kind : "?", w, h, format);
    else std::snprintf(what, sizeof what, "%s", kind ? kind : "?");
    NXLOG_I("nvn.pool", "pool %p, %llu MiB (flags 0x%x): placed objects now reach %.1f MiB, %.1f%% of it (%llu placed; this one: %s, %llu KiB at "
            "offset 0x%llx)", static_cast<void*>(p->base), static_cast<unsigned long long>(p->size >> 20), static_cast<unsigned>(p->flags),
            static_cast<double>(end) / (1 << 20), pct, static_cast<unsigned long long>(p->placed_count.load(std::memory_order_relaxed)),
            what, static_cast<unsigned long long>(size >> 10), static_cast<unsigned long long>(offset));
}

std::string recent_allocs_summary() {
    std::string out;
    char b[320];
    std::snprintf(b, sizeof b, "nvn state: texture pool handles %lld / %lld slots, nvn init failures %llu\n",
                  static_cast<long long>(g_tex_pool_handles.load(std::memory_order_relaxed)),
                  static_cast<long long>(g_tex_pool_slots.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_nvn_fail_total.load(std::memory_order_relaxed)));
    out += b;
    std::unique_lock<std::mutex> lk(g_recent_mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        out += "nvn recent: (busy)\n";
        return out;
    }
    if (g_recent_failed_seq) {
        out += "nvn recent init failures:\n";
        const uint64_t count = std::min<uint64_t>(g_recent_failed_seq, kRecentFailed);
        const uint64_t start = g_recent_failed_seq - count;
        for (uint64_t i = start; i < g_recent_failed_seq; ++i) {
            const RecentFailure& f = g_recent_failed[static_cast<size_t>(i % kRecentFailed)];
            std::snprintf(b, sizeof b, "  [tid %u] %s: %s (pool %p/%llu MiB, ofs 0x%llx, size 0x%llx, %dx%d fmt %d)\n",
                          f.tid, f.api, f.why, f.pool_base, static_cast<unsigned long long>(f.pool_size >> 20),
                          static_cast<unsigned long long>(f.offset), static_cast<unsigned long long>(f.size),
                          f.w, f.h, f.format);
            out += b;
        }
    }
    if (g_recent_placed_seq) {
        out += "nvn recent placements (oldest to newest):\n";
        const uint64_t count = std::min<uint64_t>(g_recent_placed_seq, kRecentPlaced);
        const uint64_t start = g_recent_placed_seq - count;
        for (uint64_t i = start; i < g_recent_placed_seq; ++i) {
            const RecentPlacement& e = g_recent_placed[static_cast<size_t>(i % kRecentPlaced)];
            if (e.w > 0) {
                std::snprintf(b, sizeof b,
                              "  [tid %u] %s %dx%dx%d lv=%d ly=%d fmt=%d size=0x%llx align=0x%llx pool=%p(%lluM,0x%x) +0x%llx\n",
                              e.tid, e.kind, e.w, e.h, e.depth, e.levels, e.layers, e.format,
                              static_cast<unsigned long long>(e.size), static_cast<unsigned long long>(e.align),
                              e.pool_base, static_cast<unsigned long long>(e.pool_size >> 20), e.pool_flags,
                              static_cast<unsigned long long>(e.offset));
            } else {
                std::snprintf(b, sizeof b, "  [tid %u] %s fmt=%d size=0x%llx pool=%p(%lluM,0x%x) +0x%llx\n",
                              e.tid, e.kind, e.format, static_cast<unsigned long long>(e.size),
                              e.pool_base, static_cast<unsigned long long>(e.pool_size >> 20), e.pool_flags,
                              static_cast<unsigned long long>(e.offset));
            }
            out += b;
        }
    }
    return out;
}

std::string pool_fill_report() {
    std::shared_lock<std::shared_mutex> lk(g_pool_mu, std::try_to_lock);
    if (!lk.owns_lock()) return "graphics pools: (busy)\n";
    std::string out = "graphics pools (highest end of a texture or buffer placed in it / its size):\n";
    size_t n = 0;
    for (const auto& [gpu_base, p] : g_pools) {
        if (p->is_virtual || p->size < (1ull << 20)) continue;
        const uint64_t end = p->placed_end.load(std::memory_order_relaxed);
        char b[256];
        std::snprintf(b, sizeof b, "  pool %p, %llu MiB (flags 0x%x): %.1f MiB, %.1f%%, %llu placed\n", static_cast<void*>(p->base),
                      static_cast<unsigned long long>(p->size >> 20), static_cast<unsigned>(p->flags), static_cast<double>(end) / (1 << 20),
                      100.0 * static_cast<double>(end) / static_cast<double>(p->size),
                      static_cast<unsigned long long>(p->placed_count.load(std::memory_order_relaxed)));
        out += b;
        ++n;
    }
    if (!n) out += "  (none)\n";
    return out;
}

uint64_t pool_registry_gen() { return g_pool_gen.load(std::memory_order_acquire); }

PoolHit pool_lookup(uint64_t gpu_address) {
    static const bool cache = pool_cache_on();
    // The generation is read before the cache and before the map: a change made after this load bumps it again, so an entry filled from a
    // map that already had the change is stored under the old generation and missed next time (never the reverse).
    const uint64_t gen = cache ? g_pool_gen.load(std::memory_order_acquire) : 0;
    if (cache) {
        for (int i = 0; i < 2; ++i) {
            const PoolCacheEntry& e = t_pool_cache[i];
            if (e.gen == gen && gpu_address >= e.lo && gpu_address < e.hi) {
                ft::split_count(ft::kCntPoolHit);
                if (i) std::swap(t_pool_cache[0], t_pool_cache[1]);
                return {t_pool_cache[0].pool, gpu_address - t_pool_cache[0].lo};
            }
        }
        ft::split_count(ft::kCntPoolMiss);
    }
    std::shared_lock<std::shared_mutex> lk(g_pool_mu);
    auto it = g_pools.upper_bound(gpu_address);
    if (it == g_pools.begin()) return {};
    --it;
    MemoryPool* p = it->second;
    if (gpu_address >= p->gpu_base + p->size) return {};
    if (cache) {
        t_pool_cache[1] = t_pool_cache[0];
        t_pool_cache[0] = {gen, p->gpu_base, p->gpu_base + p->size, p};
    }
    return {p, gpu_address - p->gpu_base};
}

}  // namespace nxrt::nvn::be

std::string nxrt::nvn::pool_fill() { return be::pool_fill_report(); }
std::string nxrt::nvn::recent_allocs_report() { return be::recent_allocs_summary(); }
