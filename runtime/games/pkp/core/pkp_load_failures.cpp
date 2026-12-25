// SPDX-License-Identifier: GPL-3.0-or-later
// Game layer: a line in the log when the game fails to create a resource (3.0.0).
//
// The game's resource manager sets the top bit of its state word when a resource cannot be created. From then on its loader threads
// skip every waiting resource, so whatever waits for one waits for good: a loading screen that stays black or stuck on Ditto (#1371, #1478).
// The game has a message for each of these places, but its log is compiled out, so nothing said which resource it was or why.
// These mid hooks sit on the three failure paths only: nothing runs while loading works. They write nothing to the game, and the name
// comes from the lookup the game itself makes at that very place. The graphics pools' fill and the game's malloc heap free bytes go with
// the first failure, since a full pool (#1305) or exhausted CPU heap can land here; the state word is also a section of the freeze dump.
#include "core/pkp_load_failures.h"
#include "core/pkp_game_version.h"
#include "core/pkp_guest.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

#include "nxrt/diag.h"
#include "nxrt/log.h"
#include "nxrt/memory.h"
#include "nxrt/nvn_backend.h"
#include "nxrt/nxmodule.h"
#include "nxrt/services.h"
#include "nxrt/svc.h"

namespace nxrt::games::pkp {
namespace {

constexpr const char* kTag = "pkp";

// main offsets of 3.0.0 (install() leaves the feature out of any other build)
constexpr uint64_t kCreateFailed = 0x213c594;    // mid: the factory returned null; x0 = the resource's record, x1 = the manager
constexpr uint64_t kLoadFailedA = 0x21363e0;     // mid: a file's resource failed; w1 = the file's id, x25 = the manager
constexpr uint64_t kLoadFailedB = 0x2136940;     // mid: the same in the other loader path; w1 = the file's id, x20 = the manager + kQueues
constexpr uint64_t kResourceName = 0x213c7e0;    // (record, manager) -> a pointer to the resource's file header, or null
constexpr uint64_t kManager = 0x3732800;         // the manager's pointer
constexpr uint64_t kMallocHeap = 0x3854b70;      // nn::mem::StandardAllocator over the game heap (3.0.0)

constexpr uint64_t kQueues = 0x208, kState = 0x2c0;
constexpr uint64_t kRequests = 0x2d4;            // u32[3], bits the loader scan passes on at its end: raised, passed on, refused
constexpr uint32_t kStopped = 0x80000000u;       // kState: a resource could not be created
constexpr uint64_t kRecordType = 8;
constexpr uint64_t kHeaderHasName = 0x10, kHeaderNameAt = 0x14;   // u32 each; the name is at header + [kHeaderNameAt]
constexpr uint64_t kMiB = 1ull << 20;

constexpr uint32_t kMaxLines = 32;

std::atomic<uint64_t> g_base{0};
std::atomic<uint32_t> g_failures{0};
std::atomic<uint32_t> g_ctx_dumps{0};

uint32_t state_of(uint64_t manager) {
    uint32_t v = 0;
    guest::read(manager + kState, v);
    return v;
}

std::string name_of(::Ctx* c, uint64_t record, uint64_t manager) {
    const uint64_t header = guest::deref(guest::call_n<2>(c, g_base.load(std::memory_order_relaxed) + kResourceName, {record, manager}));
    uint32_t has_name = 0, at = 0;
    if (!header || !guest::read(header + kHeaderHasName, has_name) || !has_name || !guest::read(header + kHeaderNameAt, at)) return "unknown";
    std::string name;
    for (char ch = 0; name.size() < 200 && guest::read(header + at + name.size(), ch) && ch >= 0x20 && ch < 0x7f;) name += ch;
    return name.empty() ? "unknown" : name;
}

void log_heap_snapshot(::Ctx* c) {
    const uint64_t base = g_base.load(std::memory_order_relaxed);
    if (!base || !c) return;
    const uint64_t free_fn = nxmodule_find_export("_ZNK2nn3mem17StandardAllocator16GetTotalFreeSizeEv");
    const uint64_t block_fn = nxmodule_find_export("_ZNK2nn3mem17StandardAllocator18GetAllocatableSizeEv");
    if (!free_fn || !block_fn) return;
    const uint64_t left = guest::call(c, free_fn, base + kMallocHeap);
    const uint64_t block = guest::call(c, block_fn, base + kMallocHeap);
    NXLOG_W(kTag, "resource loading: game heap %.1f MiB free (largest block %.1f MiB, total heap %llu MiB)",
            static_cast<double>(left) / kMiB, static_cast<double>(block) / kMiB,
            static_cast<unsigned long long>(svc_current_heap_size() / kMiB));
}

void log_multiline(const std::string& text) {
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at), stop = end == std::string::npos ? text.size() : end;
        if (stop > at) NXLOG_W(kTag, "resource loading: %.*s", static_cast<int>(stop - at), text.c_str() + at);
        at = stop + 1;
    }
}

bool has_printable_run(const uint8_t* p, size_t n, size_t min_len, std::string& out) {
    size_t len = 0;
    while (len < n && p[len] >= 0x20 && p[len] < 0x7f) ++len;
    if (len < min_len) return false;
    out.assign(reinterpret_cast<const char*>(p), len);
    return true;
}

bool has_known_magic(const uint8_t* p, size_t n) {
    static constexpr const char* kMagics[] = {"G1T", "G1M", "G2S", "KTGL", "KTSR", "GT1G", "KTSL", "IDRK", "RDB", "KTF2", "FRES"};
    for (const char* m : kMagics) {
        const size_t ml = std::strlen(m);
        for (size_t i = 0; i + ml <= n; ++i)
            if (std::memcmp(p + i, m, ml) == 0) return true;
    }
    return false;
}

void probe_reg_ptr(const char* name, uint64_t val, bool always_dump) {
    uint8_t buf[64]{};
    if (!guest::read(val, buf, sizeof buf)) return;
    std::string str;
    const bool ascii = has_printable_run(buf, sizeof buf, 4, str);
    const bool magic = has_known_magic(buf, sizeof buf);
    if (ascii || magic || always_dump) {
        char hex[3 * 32 + 1]{};
        for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 3, 4, "%02x ", buf[i]);
        char prev[33]{};
        for (int i = 0; i < 32; ++i) prev[i] = (buf[i] >= 0x20 && buf[i] < 0x7f) ? static_cast<char>(buf[i]) : '.';
        NXLOG_W(kTag, "resource loading:   %s=0x%llx -> [%s] |%s|%s%s", name, static_cast<unsigned long long>(val), hex, prev,
                ascii ? " str=" : "", ascii ? str.c_str() : "");
    }
    if (!always_dump) return;
    for (size_t off = 0; off <= 0x28; off += 8) {
        uint64_t sub = 0;
        std::memcpy(&sub, buf + off, 8);
        uint8_t sbuf[64]{};
        std::string sstr;
        if (guest::read(sub, sbuf, sizeof sbuf) && (has_printable_run(sbuf, sizeof sbuf, 4, sstr) || has_known_magic(sbuf, sizeof sbuf))) {
            char sprev[33]{};
            for (int i = 0; i < 32; ++i) sprev[i] = (sbuf[i] >= 0x20 && sbuf[i] < 0x7f) ? static_cast<char>(sbuf[i]) : '.';
            NXLOG_W(kTag, "resource loading:     [%s+0x%zx]=0x%llx -> |%s|%s%s", name, off, static_cast<unsigned long long>(sub), sprev,
                    sstr.empty() ? "" : " str=", sstr.c_str());
        }
    }
}

void log_load_context(const ::Ctx* c) {
    if (!c) return;
    NXLOG_W(kTag, "resource loading: regs x0=%llx x1=%llx x2=%llx x3=%llx x4=%llx x5=%llx x6=%llx x7=%llx",
            static_cast<unsigned long long>(c->x[0]), static_cast<unsigned long long>(c->x[1]),
            static_cast<unsigned long long>(c->x[2]), static_cast<unsigned long long>(c->x[3]),
            static_cast<unsigned long long>(c->x[4]), static_cast<unsigned long long>(c->x[5]),
            static_cast<unsigned long long>(c->x[6]), static_cast<unsigned long long>(c->x[7]));
    NXLOG_W(kTag, "resource loading: regs x19=%llx x20=%llx x21=%llx x22=%llx x23=%llx x24=%llx x25=%llx x26=%llx x27=%llx x28=%llx sp=%llx lr=%llx",
            static_cast<unsigned long long>(c->x[19]), static_cast<unsigned long long>(c->x[20]),
            static_cast<unsigned long long>(c->x[21]), static_cast<unsigned long long>(c->x[22]),
            static_cast<unsigned long long>(c->x[23]), static_cast<unsigned long long>(c->x[24]),
            static_cast<unsigned long long>(c->x[25]), static_cast<unsigned long long>(c->x[26]),
            static_cast<unsigned long long>(c->x[27]), static_cast<unsigned long long>(c->x[28]),
            static_cast<unsigned long long>(c->x[31]), static_cast<unsigned long long>(c->x[30]));
    static constexpr struct { const char* name; int idx; bool always; } kProbes[] = {
        {"x0", 0, true}, {"x2", 2, true}, {"x3", 3, true}, {"x4", 4, false}, {"x5", 5, false},
        {"x19", 19, true}, {"x20", 20, true}, {"x21", 21, true}, {"x22", 22, true}, {"x23", 23, true},
        {"x24", 24, true}, {"x25", 25, false}, {"x26", 26, false}, {"x27", 27, false}, {"x28", 28, false},
    };
    for (const auto& p : kProbes) probe_reg_ptr(p.name, c->x[p.idx], p.always);
}

void probe_gt1g_blob(const char* label, uint64_t addr) {
    uint8_t hdr[64]{};
    if (!addr || !guest::read(addr, hdr, sizeof hdr)) return;
    const bool gt1g = (std::memcmp(hdr, "GT1G", 4) == 0 || std::memcmp(hdr, "G1TG", 4) == 0);
    if (!gt1g) return;
    uint32_t w[16]{};
    std::memcpy(w, hdr, sizeof w);
    NXLOG_W(kTag,
            "resource loading:   %s=0x%llx GT1G header: magic=%08x ver=%08x fsize=0x%x tbl_ofs=0x%x tex_cnt=%u plat=0x%x extra=0x%x w7=0x%x",
            label, static_cast<unsigned long long>(addr), w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    // Dump the first up to 4 sub-texture table offsets & sub-headers (if table offset is sane inside fsize).
    if (w[3] >= 0x1c && w[3] < 0x10000 && w[4] > 0 && w[4] <= 1024) {
        const uint32_t show = std::min<uint32_t>(w[4], 4);
        for (uint32_t i = 0; i < show; ++i) {
            uint32_t rel = 0;
            if (!guest::read(addr + w[3] + uint64_t{i} * 4, rel)) break;
            uint32_t sh[4]{};
            if (rel < 0x10000000u && guest::read(addr + w[3] + rel, sh, sizeof sh)) {
                const uint8_t mip_sys = static_cast<uint8_t>(sh[0] & 0xffu);
                const uint8_t fmt = static_cast<uint8_t>((sh[0] >> 8) & 0xffu);
                const uint8_t dim = static_cast<uint8_t>((sh[0] >> 16) & 0xffu);
                const uint8_t ex = static_cast<uint8_t>((sh[0] >> 24) & 0xffu);
                NXLOG_W(kTag,
                        "resource loading:     GT1G tex[%u] @+0x%x: hdr=%08x %08x %08x %08x (mips=%u sys=%u g1t_fmt=0x%02x dx=%u dy=%u ex=0x%02x)",
                        i, rel, sh[0], sh[1], sh[2], sh[3], static_cast<unsigned>(mip_sys >> 4), static_cast<unsigned>(mip_sys & 0xfu),
                        static_cast<unsigned>(fmt), static_cast<unsigned>(1u << (dim & 0xfu)), static_cast<unsigned>(1u << (dim >> 4)),
                        static_cast<unsigned>(ex));
            }
        }
    }
}

void probe_resource_record(uint64_t record) {
    uint64_t q[16]{};
    if (!record || !guest::read(record, q, sizeof q)) return;
    for (int i = 0; i < 16; i += 4) {
        NXLOG_W(kTag, "resource loading:   record+0x%02x: %016llx %016llx %016llx %016llx",
                i * 8, static_cast<unsigned long long>(q[i]), static_cast<unsigned long long>(q[i + 1]),
                static_cast<unsigned long long>(q[i + 2]), static_cast<unsigned long long>(q[i + 3]));
    }
    for (int i = 0; i < 16; ++i) {
        if (q[i] < 0x100000000ull || q[i] > 0x7fffffffffffll) continue;
        char lbl[32];
        std::snprintf(lbl, sizeof lbl, "record[+0x%02x]", i * 8);
        probe_gt1g_blob(lbl, q[i]);
        // Also check one level deeper (+0x00..+0x28) for data buffer pointer inside a wrapper object.
        uint64_t sub[6]{};
        if (guest::read(q[i], sub, sizeof sub)) {
            for (int j = 0; j < 6; ++j) {
                if (sub[j] < 0x100000000ull || sub[j] > 0x7fffffffffffll) continue;
                std::snprintf(lbl, sizeof lbl, "record[+0x%02x][+0x%02x]", i * 8, j * 8);
                probe_gt1g_blob(lbl, sub[j]);
            }
        }
    }
}

// Whether this failure gets a line. The first one also says what it means, how full the graphics pools are, and how much CPU heap is left.
bool count_failure(::Ctx* c) {
    const uint32_t n = g_failures.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) {
        NXLOG_W(kTag, "resource loading: the game could not create a resource (next lines) and loads nothing more after that");
        log_multiline(nvn::pool_fill());
        log_heap_snapshot(c);
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        NXLOG_W(kTag, "resource loading: host tid %lu, page %lu B, told %llu MiB, heap reserved %llu MiB, committed %llu MiB, charged %llu MiB",
                static_cast<unsigned long>(GetCurrentThreadId()), static_cast<unsigned long>(si.dwPageSize),
                static_cast<unsigned long long>(svc_total_memory() / kMiB),
                static_cast<unsigned long long>(mem::heap_reserved() / kMiB),
                static_cast<unsigned long long>(mem::heap_committed() / kMiB),
                static_cast<unsigned long long>(mem::heap_charged() / kMiB));
        log_multiline(nvn::recent_allocs_report());
        log_multiline(services::romfs_recent_reads());
        log_multiline(nvn::backend_diag_report());
    }
    return n < kMaxLines;
}

int hook_create_failed(::Ctx* c, uint64_t, void*) {
    if (!count_failure(c)) return 0;
    const uint64_t record = c->x[0], manager = c->x[1];
    uint32_t type = 0, flags = 0;
    guest::read(record, flags);
    guest::read(record + kRecordType, type);
    NXLOG_W(kTag, "resource loading: failed to create \"%s\" (type 0x%08x, record flags 0x%08x, manager state before it 0x%08x)",
            name_of(c, record, manager).c_str(), type, flags, state_of(manager));
    if (g_ctx_dumps.fetch_add(1, std::memory_order_relaxed) < 4) {
        log_load_context(c);
        probe_resource_record(record);
    }
    return 0;
}

int load_failed(::Ctx* c, uint64_t manager, const char* path) {
    if (count_failure(c)) {
        NXLOG_W(kTag, "resource loading: file %u failed (%s, manager state 0x%08x)", static_cast<uint32_t>(c->x[1]), path, state_of(manager));
        if (g_ctx_dumps.fetch_add(1, std::memory_order_relaxed) < 4) log_load_context(c);
    }
    return 0;
}
int hook_load_failed_a(::Ctx* c, uint64_t, void*) { return load_failed(c, c->x[25], "path A"); }
int hook_load_failed_b(::Ctx* c, uint64_t, void*) { return load_failed(c, c->x[20] - kQueues, "path B"); }

std::string report() {
    const uint64_t base = g_base.load(std::memory_order_relaxed);
    const uint64_t manager = base ? guest::deref(base + kManager) : 0;
    uint32_t state = 0, req[3] = {};
    char b[240];
    if (!manager || !guest::read(manager + kState, state)) return "resource loading: no manager yet\n";
    guest::read(manager + kRequests, req);
    std::snprintf(b, sizeof b, "resource loading: manager state 0x%08x (%s), requests %08x %08x %08x, %u failures seen\n", state,
                  state & kStopped ? "stopped: a resource could not be created" : "not stopped", req[0], req[1], req[2],
                  g_failures.load(std::memory_order_relaxed));
    return b;
}

void install(const FeatureInstall& in) {
    if constexpr (kGameBuild != 300) return;
    g_base = in.base;
    in.hooks.add_mid(in.base + kCreateFailed, &hook_create_failed);
    in.hooks.add_mid(in.base + kLoadFailedA, &hook_load_failed_a);
    in.hooks.add_mid(in.base + kLoadFailedB, &hook_load_failed_b);
    static std::once_flag once;
    std::call_once(once, [] { diag_add_report(&report); });
}

void remove() {
    g_failures = 0;
    g_ctx_dumps = 0;
}   // g_base stays: a loader thread may still be inside a hook

}  // namespace

std::string load_failures_report() { return report(); }

const Feature kLoadFailuresFeature = {.name = "load_failures", .install = &install, .remove = &remove};

}  // namespace nxrt::games::pkp
