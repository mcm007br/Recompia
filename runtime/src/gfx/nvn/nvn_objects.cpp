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
#include <vector>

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

constexpr size_t kRecentPlaced = 32;
constexpr size_t kRecentFailed = 8;
constexpr size_t kRecentFinalized = 16;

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
    char api[32] = {};
    char why[56] = {};
};

struct RecentFinalize {
    const void* pool_base = nullptr;
    uint64_t pool_size = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t tid = 0;
    uint32_t tex_id = 0;
    int w = 0, h = 0, format = 0;
};

std::mutex g_recent_mu;
std::array<RecentPlacement, kRecentPlaced> g_recent_placed{};
uint64_t g_recent_placed_seq = 0;
std::array<RecentFailure, kRecentFailed> g_recent_failed{};
uint64_t g_recent_failed_seq = 0;
std::array<RecentFinalize, kRecentFinalized> g_recent_finalized{};
uint64_t g_recent_finalized_seq = 0;
std::atomic<uint64_t> g_nvn_fail_total{0};
std::atomic<int64_t> g_tex_pool_slots{0};
std::atomic<int64_t> g_tex_pool_handles{0};
std::atomic<int64_t> g_smp_pool_slots{0};
std::atomic<int64_t> g_smp_pool_handles{0};

struct NvnObjStats {
    std::atomic<uint64_t> ok{0};
    std::atomic<uint64_t> fail{0};
};
std::array<NvnObjStats, static_cast<size_t>(NvnObjKind::Count)> g_obj_stats{};
std::atomic<uint64_t> g_prog_set_unlinked{0};

const char* obj_kind_name(NvnObjKind k) {
    switch (k) {
        case NvnObjKind::MemoryPool: return "mempool";
        case NvnObjKind::Buffer: return "buffer";
        case NvnObjKind::TexturePool: return "texpool";
        case NvnObjKind::SamplerPool: return "smppool";
        case NvnObjKind::Sampler: return "sampler";
        case NvnObjKind::Program: return "program";
        case NvnObjKind::ProgramSetShaders: return "set_shaders";
        case NvnObjKind::CommandBuffer: return "cmdbuf";
        case NvnObjKind::Sync: return "sync";
        case NvnObjKind::Event: return "event";
        case NvnObjKind::Window: return "window";
        case NvnObjKind::MapVirtual: return "map_virtual";
        default: return "?";
    }
}

struct LiveTexRec {
    const Texture* tex = nullptr;
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t pool_ofs = 0;
    const void* pool_base = nullptr;
    uint32_t tid = 0;
    uint32_t tex_id = 0;
    int w = 0, h = 0, format = 0;
};
struct OverlapEvent {
    LiveTexRec a{}, b{};
};
constexpr size_t kRecentOverlaps = 16;
std::mutex g_tex_range_mu;
std::multimap<uint64_t, LiveTexRec> g_live_tex_ranges;
uint64_t g_live_tex_max_len = 0;
std::array<OverlapEvent, kRecentOverlaps> g_recent_overlaps{};
uint64_t g_recent_overlaps_seq = 0;
std::atomic<uint64_t> g_tex_partial_overlaps{0};
std::atomic<uint64_t> g_tex_exact_aliases{0};
std::atomic<uint64_t> g_tex_nested_aliases{0};

constexpr size_t kRecentTexCreates = 64;
constexpr size_t kFormatCensusMax = 192;
constexpr size_t kDevInfoMax = 128;

struct TexCreateEntry {
    uint64_t seq = 0;
    uint32_t tid = 0;
    uint32_t tex_id = 0;
    int target = 0, w = 0, h = 0, d = 0, samples = 0, format = 0;
    uint32_t levels = 0, layers = 0, flags = 0;
    uint64_t storage_size = 0, align = 0, pool_size = 0;
    int64_t offset = 0;
    uint32_t pool_flags = 0;
    const void* pool_base = nullptr;
    uint8_t packaged[4] = {};
    bool has_packaged = false, ok = false, replaced = false, is_virtual = false;
    char op[12] = {};
    char fmt_name[28] = {};
    char why[44] = {};
};

struct FormatCensusRow {
    uint64_t created = 0;
    int64_t live = 0;
    uint64_t failed = 0;
    uint64_t query_zero = 0;
    uint64_t total_bytes = 0;
    int max_w = 0, max_h = 0;
    uint32_t max_lv = 0, max_ly = 0;
    uint32_t targets_mask = 0;
    uint32_t flags_mask = 0;
    char name[28] = {};
};

std::mutex g_tex_diag_mu;
std::array<TexCreateEntry, kRecentTexCreates> g_tex_creates{};
uint64_t g_tex_create_seq = 0;
uint64_t g_tex_init_ok_total = 0, g_tex_init_fail_total = 0, g_tex_query_zero_total = 0;
std::array<FormatCensusRow, kFormatCensusMax> g_fmt_census{};
std::map<int, FormatCensusRow> g_fmt_census_extra;

struct DevInfoSlot {
    std::atomic<uint64_t> calls{0};
    std::atomic<int> value{0};
};
std::array<DevInfoSlot, kDevInfoMax> g_devinfo_slots{};
std::mutex g_devinfo_extra_mu;
std::map<int, std::pair<int, uint64_t>> g_devinfo_extra;

void copy_cstr(char* dst, size_t cap, const char* src) {
    if (!cap) return;
    if (!src) { dst[0] = 0; return; }
    std::snprintf(dst, cap, "%s", src);
}

FormatCensusRow& census_row_locked(int format, const char* fmt_name) {
    FormatCensusRow& row = (format >= 0 && static_cast<size_t>(format) < kFormatCensusMax)
                               ? g_fmt_census[static_cast<size_t>(format)]
                               : g_fmt_census_extra[format];
    if (!row.name[0] && fmt_name && fmt_name[0]) copy_cstr(row.name, sizeof row.name, fmt_name);
    return row;
}
}  // namespace

void tex_note_create(const char* op, bool ok, const char* why, uint32_t tex_id, const TextureBuilderInfo& b, const char* fmt_name,
                     uint32_t levels, uint32_t layers, uint64_t storage_size, uint64_t align, const MemoryPool* pool, bool replaced) {
    std::lock_guard<std::mutex> lk(g_tex_diag_mu);
    const uint64_t seq = ++g_tex_create_seq;
    TexCreateEntry& e = g_tex_creates[static_cast<size_t>((seq - 1) % kRecentTexCreates)];
    e = TexCreateEntry{};
    e.seq = seq;
    e.tid = static_cast<uint32_t>(GetCurrentThreadId());
    e.tex_id = tex_id;
    e.target = b.target;
    e.w = b.width;
    e.h = b.height;
    e.d = b.depth;
    e.samples = b.samples;
    e.format = b.format;
    e.levels = levels;
    e.layers = layers;
    e.flags = static_cast<uint32_t>(b.flags);
    e.storage_size = storage_size;
    e.align = align;
    e.offset = static_cast<int64_t>(b.offset);
    if (pool) {
        e.pool_base = pool->base;
        e.pool_size = pool->size;
        e.pool_flags = static_cast<uint32_t>(pool->flags);
        e.is_virtual = pool->is_virtual;
    }
    e.has_packaged = b.has_packaged_layout;
    for (int i = 0; i < 4; ++i) e.packaged[i] = b.packaged_layout[i];
    e.ok = ok;
    e.replaced = replaced;
    copy_cstr(e.op, sizeof e.op, op ? op : "init");
    copy_cstr(e.fmt_name, sizeof e.fmt_name, fmt_name ? fmt_name : "?");
    copy_cstr(e.why, sizeof e.why, why ? why : "");

    const bool is_query = op && op[0] == 'g';
    FormatCensusRow& row = census_row_locked(b.format, fmt_name);
    if (b.target >= 0 && b.target < 32) row.targets_mask |= (1u << static_cast<uint32_t>(b.target));
    row.flags_mask |= static_cast<uint32_t>(b.flags);
    if (b.width > row.max_w) row.max_w = b.width;
    if (b.height > row.max_h) row.max_h = b.height;
    if (levels > row.max_lv) row.max_lv = levels;
    if (layers > row.max_ly) row.max_ly = layers;
    if (is_query) {
        row.query_zero++;
        g_tex_query_zero_total++;
    } else if (ok) {
        row.created++;
        if (!replaced) row.live++;
        row.total_bytes += storage_size;
        g_tex_init_ok_total++;
    } else {
        row.failed++;
        g_tex_init_fail_total++;
    }
}

void tex_note_finalize(int format) {
    std::lock_guard<std::mutex> lk(g_tex_diag_mu);
    if (format >= 0 && static_cast<size_t>(format) < kFormatCensusMax) {
        auto& row = g_fmt_census[static_cast<size_t>(format)];
        if (row.live > 0) row.live--;
    } else {
        auto it = g_fmt_census_extra.find(format);
        if (it != g_fmt_census_extra.end() && it->second.live > 0) it->second.live--;
    }
}

void device_info_note(int info, int value) {
    if (info >= 0 && static_cast<size_t>(info) < kDevInfoMax) {
        DevInfoSlot& s = g_devinfo_slots[static_cast<size_t>(info)];
        s.value.store(value, std::memory_order_relaxed);
        s.calls.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    std::lock_guard<std::mutex> lk(g_devinfo_extra_mu);
    auto& e = g_devinfo_extra[info];
    e.first = value;
    e.second++;
}

std::string texture_diag_summary() {
    std::string out;
    std::unique_lock<std::mutex> lk(g_tex_diag_mu, std::try_to_lock);
    if (!lk.owns_lock()) return "nvn texture diag: (busy)\n";
    char b[384];
    std::snprintf(b, sizeof b,
                  "nvn texture census: init_ok=%llu init_fail=%llu builder_zero=%llu (seq=%llu)\n",
                  static_cast<unsigned long long>(g_tex_init_ok_total),
                  static_cast<unsigned long long>(g_tex_init_fail_total),
                  static_cast<unsigned long long>(g_tex_query_zero_total),
                  static_cast<unsigned long long>(g_tex_create_seq));
    out += b;
    struct RowRef { int fmt; const FormatCensusRow* row; };
    std::vector<RowRef> rows;
    for (size_t i = 0; i < kFormatCensusMax; ++i) {
        const auto& r = g_fmt_census[i];
        if (r.created || r.failed || r.query_zero) rows.push_back({static_cast<int>(i), &r});
    }
    for (const auto& [fmt, r] : g_fmt_census_extra) {
        if (r.created || r.failed || r.query_zero) rows.push_back({fmt, &r});
    }
    std::sort(rows.begin(), rows.end(), [](const RowRef& a, const RowRef& b) {
        if (a.row->failed != b.row->failed) return a.row->failed > b.row->failed;
        if (a.row->query_zero != b.row->query_zero) return a.row->query_zero > b.row->query_zero;
        return a.row->created > b.row->created;
    });
    for (size_t i = 0; i < rows.size() && i < 48; ++i) {
        const FormatCensusRow& r = *rows[i].row;
        std::snprintf(b, sizeof b,
                      "  fmt %d (%s): ok=%llu live=%lld fail=%llu q0=%llu bytes=%.1f MiB max=%dx%d lv=%u ly=%u tgt=0x%x flg=0x%x\n",
                      rows[i].fmt, r.name[0] ? r.name : "?",
                      static_cast<unsigned long long>(r.created), static_cast<long long>(r.live),
                      static_cast<unsigned long long>(r.failed), static_cast<unsigned long long>(r.query_zero),
                      static_cast<double>(r.total_bytes) / (1 << 20), r.max_w, r.max_h, r.max_lv, r.max_ly,
                      r.targets_mask, r.flags_mask);
        out += b;
    }
    if (g_tex_create_seq) {
        const uint64_t count = std::min<uint64_t>(g_tex_create_seq, kRecentTexCreates);
        const uint64_t start = g_tex_create_seq - count;
        std::snprintf(b, sizeof b, "nvn last %llu texture creates/builder-zeros (oldest to newest):\n",
                      static_cast<unsigned long long>(count));
        out += b;
        for (uint64_t i = start; i < g_tex_create_seq; ++i) {
            const TexCreateEntry& e = g_tex_creates[static_cast<size_t>(i % kRecentTexCreates)];
            char pkg[24] = "no";
            if (e.has_packaged) std::snprintf(pkg, sizeof pkg, "%02x%02x%02x%02x", e.packaged[0], e.packaged[1], e.packaged[2], e.packaged[3]);
            std::snprintf(b, sizeof b,
                          "  #%llu [tid %u] %s %s%s id=%u tgt=%d %dx%dx%d lv=%u ly=%u smp=%d fmt=%d(%s) flg=0x%x pkg=%s sz=0x%llx aln=0x%llx pool=%p(%lluM,0x%x%s) +0x%llx%s%s\n",
                          static_cast<unsigned long long>(e.seq), e.tid, e.op, e.ok ? "ok" : "FAIL",
                          e.replaced ? "(repl)" : "", e.tex_id, e.target, e.w, e.h, e.d, e.levels, e.layers, e.samples,
                          e.format, e.fmt_name, e.flags, pkg,
                          static_cast<unsigned long long>(e.storage_size), static_cast<unsigned long long>(e.align),
                          e.pool_base, static_cast<unsigned long long>(e.pool_size >> 20), e.pool_flags,
                          e.is_virtual ? ",virt" : "", static_cast<unsigned long long>(e.offset),
                          e.why[0] ? " why=" : "", e.why);
            out += b;
        }
    }
    return out;
}

std::string device_info_summary() {
    std::string out = "nvn device_info answers queried (enum=val[calls]):\n";
    std::string line = " ";
    size_t n = 0;
    auto push = [&](int info, int val, uint64_t calls) {
        char tok[48];
        std::snprintf(tok, sizeof tok, " 0x%02x=%d(%llu)", info, val, static_cast<unsigned long long>(calls));
        if (line.size() + std::strlen(tok) > 140) {
            out += line + "\n";
            line = " ";
        }
        line += tok;
        ++n;
    };
    for (size_t i = 0; i < kDevInfoMax; ++i) {
        const uint64_t c = g_devinfo_slots[i].calls.load(std::memory_order_relaxed);
        if (c) push(static_cast<int>(i), g_devinfo_slots[i].value.load(std::memory_order_relaxed), c);
    }
    {
        std::unique_lock<std::mutex> lk(g_devinfo_extra_mu, std::try_to_lock);
        if (lk.owns_lock()) {
            for (const auto& [k, v] : g_devinfo_extra) push(k, v.first, v.second);
        }
    }
    if (line.size() > 1) out += line + "\n";
    if (!n) out += "  (none)\n";
    return out;
}

void texture_pool_slots_add(int64_t delta) { g_tex_pool_slots.fetch_add(delta, std::memory_order_relaxed); }
void texture_pool_handles_add(int64_t delta) { g_tex_pool_handles.fetch_add(delta, std::memory_order_relaxed); }
void sampler_pool_slots_add(int64_t delta) { g_smp_pool_slots.fetch_add(delta, std::memory_order_relaxed); }
void sampler_pool_handles_add(int64_t delta) { g_smp_pool_handles.fetch_add(delta, std::memory_order_relaxed); }

void pool_note_use(MemoryPool* p, PoolUseKind kind) {
    if (!p) return;
    switch (kind) {
        case PoolUseKind::TexPool: p->tex_pools.fetch_add(1, std::memory_order_relaxed); break;
        case PoolUseKind::SmpPool: p->smp_pools.fetch_add(1, std::memory_order_relaxed); break;
        case PoolUseKind::CmdMem: p->cmd_mem_adds.fetch_add(1, std::memory_order_relaxed); break;
        case PoolUseKind::Event: p->events_bound.fetch_add(1, std::memory_order_relaxed); break;
        case PoolUseKind::MapVirt: p->map_virt_refs.fetch_add(1, std::memory_order_relaxed); break;
        case PoolUseKind::GpuAddr: p->gpu_addr_gets.fetch_add(1, std::memory_order_relaxed); break;
    }
}

void nvn_obj_note(NvnObjKind kind, bool ok) {
    const size_t idx = static_cast<size_t>(kind);
    if (idx >= g_obj_stats.size()) return;
    if (ok) g_obj_stats[idx].ok.fetch_add(1, std::memory_order_relaxed);
    else g_obj_stats[idx].fail.fetch_add(1, std::memory_order_relaxed);
}

void nvn_obj_note_unlinked() { g_prog_set_unlinked.fetch_add(1, std::memory_order_relaxed); }

void tex_range_add(const Texture* t) {
    if (!t || !t->mem || !t->storage_size) return;
    const uint64_t start = reinterpret_cast<uint64_t>(t->mem);
    const uint64_t end = start + t->storage_size;
    const MemoryPool* mp = host_of<MemoryPool>(t->b.pool);
    LiveTexRec rec{};
    rec.tex = t;
    rec.start = start;
    rec.end = end;
    rec.pool_ofs = t->b.offset >= 0 ? static_cast<uint64_t>(t->b.offset) : 0;
    rec.pool_base = mp ? static_cast<const void*>(mp->base) : static_cast<const void*>(t->mem);
    rec.tid = static_cast<uint32_t>(GetCurrentThreadId());
    rec.tex_id = t->id;
    rec.w = t->b.width;
    rec.h = t->b.height;
    rec.format = t->b.format;

    OverlapEvent hit{};
    bool partial = false;
    {
        std::lock_guard<std::mutex> lk(g_tex_range_mu);
        if (t->storage_size > g_live_tex_max_len) g_live_tex_max_len = t->storage_size;
        const uint64_t min_start = start > g_live_tex_max_len ? start - g_live_tex_max_len : 0;
        auto it = g_live_tex_ranges.lower_bound(min_start);
        for (; it != g_live_tex_ranges.end() && it->first < end; ++it) {
            const LiveTexRec& o = it->second;
            if (o.end <= start || o.tex == t) continue;
            if (o.start == start && o.end == end) {
                g_tex_exact_aliases.fetch_add(1, std::memory_order_relaxed);
            } else if ((o.start <= start && end <= o.end) || (start <= o.start && o.end <= end)) {
                g_tex_nested_aliases.fetch_add(1, std::memory_order_relaxed);
            } else if (!partial) {
                partial = true;
                hit.a = o;
                hit.b = rec;
                g_tex_partial_overlaps.fetch_add(1, std::memory_order_relaxed);
                g_recent_overlaps[static_cast<size_t>(g_recent_overlaps_seq++ % kRecentOverlaps)] = hit;
            }
        }
        g_live_tex_ranges.emplace(start, rec);
    }
    if (partial) {
        static std::atomic<uint32_t> s_ov_logs{0};
        if (s_ov_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            NXLOG_W("nvn.pool",
                    "LIVE TEXTURE PARTIAL OVERLAP in pool %p: old [tid %u] tex#%u %dx%d fmt=%d +0x%llx..+0x%llx vs new [tid %u] tex#%u %dx%d fmt=%d +0x%llx..+0x%llx",
                    hit.b.pool_base, hit.a.tid, hit.a.tex_id, hit.a.w, hit.a.h, hit.a.format,
                    static_cast<unsigned long long>(hit.a.pool_ofs),
                    static_cast<unsigned long long>(hit.a.pool_ofs + (hit.a.end - hit.a.start)),
                    hit.b.tid, hit.b.tex_id, hit.b.w, hit.b.h, hit.b.format,
                    static_cast<unsigned long long>(hit.b.pool_ofs),
                    static_cast<unsigned long long>(hit.b.pool_ofs + (hit.b.end - hit.b.start)));
        }
    }
}

void tex_range_remove(const Texture* t) {
    if (!t || !t->mem || !t->storage_size) return;
    const uint64_t start = reinterpret_cast<uint64_t>(t->mem);
    std::lock_guard<std::mutex> lk(g_tex_range_mu);
    auto [lo, hi] = g_live_tex_ranges.equal_range(start);
    for (auto it = lo; it != hi; ++it) {
        if (it->second.tex == t) {
            g_live_tex_ranges.erase(it);
            return;
        }
    }
}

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

void pool_note_finalize(const void* pool_base, uint64_t pool_size, uint64_t offset, uint64_t size,
                        uint32_t tex_id, int w, int h, int format) {
    std::lock_guard<std::mutex> lk(g_recent_mu);
    RecentFinalize& e = g_recent_finalized[static_cast<size_t>(g_recent_finalized_seq++ % kRecentFinalized)];
    e.pool_base = pool_base;
    e.pool_size = pool_size;
    e.offset = offset;
    e.size = size;
    e.tid = static_cast<uint32_t>(GetCurrentThreadId());
    e.tex_id = tex_id;
    e.w = w;
    e.h = h;
    e.format = format;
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
    if (kind) {
        if (kind[0] == 't') p->tex_placed.fetch_add(1, std::memory_order_relaxed);
        else if (kind[0] == 'b') p->buf_placed.fetch_add(1, std::memory_order_relaxed);
        else if (kind[0] == 's') p->shader_placed.fetch_add(1, std::memory_order_relaxed);
    }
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
    char b[384];
    std::snprintf(b, sizeof b,
                  "nvn state: texture pool handles %lld / %lld slots, sampler pool handles %lld / %lld slots, nvn init failures %llu, tex overlaps partial=%llu exact=%llu nested=%llu\n",
                  static_cast<long long>(g_tex_pool_handles.load(std::memory_order_relaxed)),
                  static_cast<long long>(g_tex_pool_slots.load(std::memory_order_relaxed)),
                  static_cast<long long>(g_smp_pool_handles.load(std::memory_order_relaxed)),
                  static_cast<long long>(g_smp_pool_slots.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_nvn_fail_total.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_tex_partial_overlaps.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_tex_exact_aliases.load(std::memory_order_relaxed)),
                  static_cast<unsigned long long>(g_tex_nested_aliases.load(std::memory_order_relaxed)));
    out += b;
    {
        std::string line = "nvn object census (ok/fail):";
        for (size_t i = 0; i < g_obj_stats.size(); ++i) {
            const uint64_t ok = g_obj_stats[i].ok.load(std::memory_order_relaxed);
            const uint64_t fl = g_obj_stats[i].fail.load(std::memory_order_relaxed);
            char tok[64];
            std::snprintf(tok, sizeof tok, " %s=%llu/%llu", obj_kind_name(static_cast<NvnObjKind>(i)),
                          static_cast<unsigned long long>(ok), static_cast<unsigned long long>(fl));
            if (line.size() + std::strlen(tok) > 150) {
                out += line + "\n";
                line = "  ";
            }
            line += tok;
        }
        char unl[48];
        std::snprintf(unl, sizeof unl, " set_shaders_unlinked=%llu",
                      static_cast<unsigned long long>(g_prog_set_unlinked.load(std::memory_order_relaxed)));
        line += unl;
        out += line + "\n";
    }
    {
        std::unique_lock<std::mutex> olk(g_tex_range_mu, std::try_to_lock);
        if (olk.owns_lock() && g_recent_overlaps_seq) {
            out += "nvn recent live texture partial overlaps (oldest to newest):\n";
            const uint64_t count = std::min<uint64_t>(g_recent_overlaps_seq, kRecentOverlaps);
            const uint64_t start = g_recent_overlaps_seq - count;
            for (uint64_t i = start; i < g_recent_overlaps_seq; ++i) {
                const OverlapEvent& ov = g_recent_overlaps[static_cast<size_t>(i % kRecentOverlaps)];
                std::snprintf(b, sizeof b,
                              "  pool=%p old=[tid %u tex#%u %dx%d fmt=%d +0x%llx..+0x%llx] vs new=[tid %u tex#%u %dx%d fmt=%d +0x%llx..+0x%llx]\n",
                              ov.b.pool_base, ov.a.tid, ov.a.tex_id, ov.a.w, ov.a.h, ov.a.format,
                              static_cast<unsigned long long>(ov.a.pool_ofs),
                              static_cast<unsigned long long>(ov.a.pool_ofs + (ov.a.end - ov.a.start)),
                              ov.b.tid, ov.b.tex_id, ov.b.w, ov.b.h, ov.b.format,
                              static_cast<unsigned long long>(ov.b.pool_ofs),
                              static_cast<unsigned long long>(ov.b.pool_ofs + (ov.b.end - ov.b.start)));
                out += b;
            }
        }
    }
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
    if (g_recent_finalized_seq) {
        out += "nvn recent texture finalizes (oldest to newest):\n";
        const uint64_t count = std::min<uint64_t>(g_recent_finalized_seq, kRecentFinalized);
        const uint64_t start = g_recent_finalized_seq - count;
        for (uint64_t i = start; i < g_recent_finalized_seq; ++i) {
            const RecentFinalize& e = g_recent_finalized[static_cast<size_t>(i % kRecentFinalized)];
            std::snprintf(b, sizeof b,
                          "  [tid %u] tex#%u %dx%d fmt=%d size=0x%llx pool=%p(%lluM) +0x%llx\n",
                          e.tid, e.tex_id, e.w, e.h, e.format, static_cast<unsigned long long>(e.size),
                          e.pool_base, static_cast<unsigned long long>(e.pool_size >> 20),
                          static_cast<unsigned long long>(e.offset));
            out += b;
        }
    }
    return out;
}

std::string pool_fill_report() {
    std::shared_lock<std::shared_mutex> lk(g_pool_mu, std::try_to_lock);
    if (!lk.owns_lock()) return "graphics pools: (busy)\n";
    std::string out = "graphics pools (highest end of a texture or buffer placed in it / its size):\n";
    size_t n = 0, small_n = 0, virt_n = 0;
    uint64_t small_bytes = 0, virt_bytes = 0;
    for (const auto& [gpu_base, p] : g_pools) {
        if (p->is_virtual) {
            ++virt_n;
            virt_bytes += p->size;
            continue;
        }
        if (p->size < (1ull << 20)) {
            ++small_n;
            small_bytes += p->size;
            continue;
        }
        const uint64_t end = p->placed_end.load(std::memory_order_relaxed);
        char b[384];
        std::snprintf(b, sizeof b,
                      "  pool %p, %llu MiB (flags 0x%x): %.1f MiB, %.1f%%, %llu placed (tex=%llu buf=%llu sh=%llu tp=%llu sp=%llu cmd=%llu ev=%llu mv=%llu addr=%llu)\n",
                      static_cast<void*>(p->base), static_cast<unsigned long long>(p->size >> 20), static_cast<unsigned>(p->flags),
                      static_cast<double>(end) / (1 << 20), 100.0 * static_cast<double>(end) / static_cast<double>(p->size),
                      static_cast<unsigned long long>(p->placed_count.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->tex_placed.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->buf_placed.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->shader_placed.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->tex_pools.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->smp_pools.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->cmd_mem_adds.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->events_bound.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->map_virt_refs.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(p->gpu_addr_gets.load(std::memory_order_relaxed)));
        out += b;
        ++n;
    }
    if (!n) out += "  (none)\n";
    if (small_n || virt_n) {
        char b[192];
        std::snprintf(b, sizeof b, "  other pools: %zu small (<1 MiB, total %llu KiB), %zu virtual (total %llu MiB)\n",
                      small_n, static_cast<unsigned long long>(small_bytes >> 10),
                      virt_n, static_cast<unsigned long long>(virt_bytes >> 20));
        out += b;
    }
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
