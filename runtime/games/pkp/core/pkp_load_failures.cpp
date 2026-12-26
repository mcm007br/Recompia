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
#include "render/pkp_gfx_heap.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "nxrt/diag.h"
#include "nxrt/gauge.h"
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
constexpr uint64_t kDepFailA = 0x213d058;        // mid (already in main.sites): resource dependency check failure exit A
constexpr uint64_t kDepFailB = 0x213d07c;        // mid (already in main.sites): resource dependency check failure exit B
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
constexpr size_t kDepRing = 8;

struct DepFailEntry {
    uint64_t site = 0, x0 = 0, x1 = 0, x2 = 0, x3 = 0, lr = 0;
    uint32_t tid = 0;
};

std::atomic<uint64_t> g_base{0};
std::atomic<uint32_t> g_failures{0};
std::atomic<uint32_t> g_ctx_dumps{0};
std::atomic<uint64_t> g_dep_fail_a{0}, g_dep_fail_b{0};
std::mutex g_dep_mu;
std::array<DepFailEntry, kDepRing> g_dep_ring{};
uint64_t g_dep_seq = 0;

uint32_t state_of(uint64_t manager) {
    uint32_t v = 0;
    guest::read(manager + kState, v);
    return v;
}

std::string read_cstr(uint64_t addr, size_t max_len = 512) {
    std::string out;
    if (!guest::ok(addr, 1)) return out;
    out.reserve(128);
    char ch = 0;
    while (out.size() < max_len && guest::read(addr + out.size(), ch) && ch != '\0') {
        const unsigned char u = static_cast<unsigned char>(ch);
        if (u >= 0x20 && u < 0x7f) out += ch;
        else if (ch == '\n' || ch == '\r' || ch == '\t') out += ' ';
        else break;
    }
    return out;
}

void dump_hex_rows(const char* prefix, uint64_t addr, size_t bytes, bool skip_zero_rows = false) {
    if (!addr || !bytes) return;
    uint8_t row[32]{};
    for (size_t off = 0; off < bytes; off += 32) {
        const size_t n = std::min<size_t>(32, bytes - off);
        if (!guest::read(addr + off, row, n)) {
            if (off == 0) NXLOG_W(kTag, "resource loading:   %s @0x%llx: <unmapped>", prefix, static_cast<unsigned long long>(addr));
            break;
        }
        if (skip_zero_rows) {
            bool nz = false;
            for (size_t i = 0; i < n; ++i)
                if (row[i]) { nz = true; break; }
            if (!nz) continue;
        }
        char hex[3 * 32 + 1]{};
        char asc[33]{};
        for (size_t i = 0; i < n; ++i) {
            std::snprintf(hex + i * 3, 4, "%02x ", row[i]);
            asc[i] = (row[i] >= 0x20 && row[i] < 0x7f) ? static_cast<char>(row[i]) : '.';
        }
        NXLOG_W(kTag, "resource loading:   %s+0x%03zx (0x%llx): [%s] |%s|", prefix, off,
                static_cast<unsigned long long>(addr + off), hex, asc);
    }
}

std::string name_of_verbose(::Ctx* c, uint64_t record, uint64_t manager) {
    const uint64_t base = g_base.load(std::memory_order_relaxed);
    const uint64_t raw = guest::call_n<2>(c, base + kResourceName, {record, manager});
    const uint64_t header = guest::deref(raw);
    uint32_t has_name = 0, at = 0;
    const bool ok_has = header && guest::read(header + kHeaderHasName, has_name);
    const bool ok_at = header && guest::read(header + kHeaderNameAt, at);
    std::string name;
    if (header && ok_has && has_name && ok_at && at < 0x100000u) name = read_cstr(header + at, 200);
    const char* why = !raw ? "kResourceName returned 0"
                    : !header ? "deref(raw) == 0"
                    : !ok_has ? "header+0x10 unreadable"
                    : !has_name ? "header has_name==0"
                    : !ok_at ? "header+0x14 unreadable"
                    : at >= 0x100000u ? "name_at out of range"
                    : name.empty() ? "empty/non-ascii at header+name_at"
                    : "ok";
    NXLOG_W(kTag,
            "resource loading:   name_of(record=0x%llx, mgr=0x%llx): raw=0x%llx header=0x%llx has_name=%u(ok=%d) name_at=0x%x(ok=%d) -> \"%s\" (%s)",
            static_cast<unsigned long long>(record), static_cast<unsigned long long>(manager),
            static_cast<unsigned long long>(raw), static_cast<unsigned long long>(header),
            has_name, ok_has ? 1 : 0, at, ok_at ? 1 : 0, name.empty() ? "unknown" : name.c_str(), why);
    if (raw && guest::ok(raw, 32)) dump_hex_rows("name_raw", raw, 32);
    if (header && header != raw && guest::ok(header, 64)) dump_hex_rows("name_hdr", header, 64);
    // Also check if `raw` itself has a header layout (+0x10/+0x14) in case kResourceName returned a direct header pointer.
    if (!header && raw && guest::ok(raw, 64)) {
        uint32_t rh = 0, rat = 0;
        if (guest::read(raw + kHeaderHasName, rh) && rh && guest::read(raw + kHeaderNameAt, rat) && rat < 0x100000u) {
            const std::string alt = read_cstr(raw + rat, 200);
            if (!alt.empty())
                NXLOG_W(kTag, "resource loading:   name_of direct(raw+0x%x): \"%s\"", rat, alt.c_str());
        }
    }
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
    const std::string full = read_cstr(val, 512);
    const bool ascii = full.size() >= 4;
    const bool magic = has_known_magic(buf, sizeof buf);
    if (ascii || magic || always_dump) {
        char hex[3 * 32 + 1]{};
        for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 3, 4, "%02x ", buf[i]);
        char prev[33]{};
        for (int i = 0; i < 32; ++i) prev[i] = (buf[i] >= 0x20 && buf[i] < 0x7f) ? static_cast<char>(buf[i]) : '.';
        NXLOG_W(kTag, "resource loading:   %s=0x%llx -> [%s] |%s|%s%s", name, static_cast<unsigned long long>(val), hex, prev,
                ascii ? " str=" : "", ascii ? full.c_str() : "");
    }
    if (!always_dump) return;
    for (size_t off = 0; off <= 0x38; off += 8) {
        uint64_t sub = 0;
        std::memcpy(&sub, buf + off, 8);
        uint8_t sbuf[64]{};
        if (!guest::read(sub, sbuf, sizeof sbuf)) continue;
        const std::string sstr = read_cstr(sub, 256);
        if (sstr.size() >= 4 || has_known_magic(sbuf, sizeof sbuf)) {
            char sprev[33]{};
            for (int i = 0; i < 32; ++i) sprev[i] = (sbuf[i] >= 0x20 && sbuf[i] < 0x7f) ? static_cast<char>(sbuf[i]) : '.';
            NXLOG_W(kTag, "resource loading:     [%s+0x%zx]=0x%llx -> |%s|%s%s", name, off, static_cast<unsigned long long>(sub), sprev,
                    sstr.size() >= 4 ? " str=" : "", sstr.size() >= 4 ? sstr.c_str() : "");
        }
    }
}

bool probe_gt1g_blob(const char* label, uint64_t addr) {
    uint8_t hdr[64]{};
    if (!addr || !guest::read(addr, hdr, sizeof hdr)) return false;
    const bool gt1g = (std::memcmp(hdr, "GT1G", 4) == 0 || std::memcmp(hdr, "G1TG", 4) == 0);
    if (gt1g) {
        uint32_t w[16]{};
        std::memcpy(w, hdr, sizeof w);
        NXLOG_W(kTag,
                "resource loading:   %s=0x%llx GT1G header: magic=%08x ver=%08x fsize=0x%x tbl_ofs=0x%x tex_cnt=%u plat=0x%x extra=0x%x w7=0x%x",
                label, static_cast<unsigned long long>(addr), w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        if (w[3] >= 0x1c && w[3] < 0x100000u && w[4] > 0 && w[4] <= 4096) {
            const uint32_t show = std::min<uint32_t>(w[4], 8);
            for (uint32_t i = 0; i < show; ++i) {
                uint32_t rel = 0;
                if (!guest::read(addr + w[3] + uint64_t{i} * 4, rel)) break;
                uint32_t sh[4]{};
                if (rel < 0x20000000u && guest::read(addr + w[3] + rel, sh, sizeof sh)) {
                    const uint8_t mip_sys = static_cast<uint8_t>(sh[0] & 0xffu);
                    const uint8_t fmt = static_cast<uint8_t>((sh[0] >> 8) & 0xffu);
                    const uint8_t dim = static_cast<uint8_t>((sh[0] >> 16) & 0xffu);
                    const uint8_t ex = static_cast<uint8_t>((sh[0] >> 24) & 0xffu);
                    NXLOG_W(kTag,
                            "resource loading:     GT1G tex[%u] @+0x%x: hdr=%08x %08x %08x %08x (mips=%u sys=%u g1t_fmt=0x%02x dx=%u dy=%u ex=0x%02x)",
                            i, rel, sh[0], sh[1], sh[2], sh[3], static_cast<unsigned>(mip_sys >> 4), static_cast<unsigned>(mip_sys & 0xfu),
                            static_cast<unsigned>(fmt), static_cast<unsigned>(1u << (dim & 0xfu)), static_cast<unsigned>(1u << (dim >> 4)),
                            static_cast<unsigned>(ex));
                } else {
                    NXLOG_W(kTag, "resource loading:     GT1G tex[%u] @+0x%x: <unreadable/oob>", i, rel);
                }
            }
        } else {
            NXLOG_W(kTag, "resource loading:     GT1G header SUSPICIOUS (tbl_ofs=0x%x tex_cnt=%u fsize=0x%x)", w[3], w[4], w[2]);
        }
        return true;
    }
    const bool known = has_known_magic(hdr, 16) || (hdr[0] == 0x78 && (hdr[1] == 0x9c || hdr[1] == 0xda || hdr[1] == 0x01 || hdr[1] == 0x5e));
    if (known) {
        dump_hex_rows(label, addr, 64);
        return true;
    }
    return false;
}

void probe_resource_record(uint64_t record) {
    uint64_t q[32]{};
    if (!record || !guest::read(record, q, sizeof q)) {
        if (record && guest::read(record, q, 16 * sizeof(uint64_t))) {
            for (int i = 0; i < 16; i += 4)
                NXLOG_W(kTag, "resource loading:   record+0x%02x: %016llx %016llx %016llx %016llx",
                        i * 8, static_cast<unsigned long long>(q[i]), static_cast<unsigned long long>(q[i + 1]),
                        static_cast<unsigned long long>(q[i + 2]), static_cast<unsigned long long>(q[i + 3]));
        }
        return;
    }
    for (int i = 0; i < 32; i += 4) {
        NXLOG_W(kTag, "resource loading:   record+0x%03x: %016llx %016llx %016llx %016llx",
                i * 8, static_cast<unsigned long long>(q[i]), static_cast<unsigned long long>(q[i + 1]),
                static_cast<unsigned long long>(q[i + 2]), static_cast<unsigned long long>(q[i + 3]));
    }
    std::vector<uint64_t> seen;
    auto mark_seen = [&](uint64_t a) {
        if (std::find(seen.begin(), seen.end(), a) != seen.end()) return false;
        if (seen.size() >= 20) return false;
        seen.push_back(a);
        return true;
    };
    for (int i = 0; i < 32; ++i) {
        if (!guest::ok(q[i], 32) || !mark_seen(q[i])) continue;
        char lbl[40];
        std::snprintf(lbl, sizeof lbl, "record[+0x%02x]", i * 8);
        if (!probe_gt1g_blob(lbl, q[i])) {
            dump_hex_rows(lbl, q[i], 32);
            const std::string s = read_cstr(q[i], 200);
            if (s.size() >= 4) NXLOG_W(kTag, "resource loading:     %s str=\"%s\"", lbl, s.c_str());
        }
        // Check one level deeper (+0x00..+0x38) for payload/header pointer inside a wrapper object.
        uint64_t sub[8]{};
        if (guest::read(q[i], sub, sizeof sub)) {
            for (int j = 0; j < 8; ++j) {
                if (!guest::ok(sub[j], 32) || !mark_seen(sub[j])) continue;
                std::snprintf(lbl, sizeof lbl, "record[+0x%02x][+0x%02x]", i * 8, j * 8);
                if (!probe_gt1g_blob(lbl, sub[j])) {
                    const std::string s = read_cstr(sub[j], 200);
                    if (s.size() >= 4) NXLOG_W(kTag, "resource loading:     %s=0x%llx str=\"%s\"", lbl, static_cast<unsigned long long>(sub[j]), s.c_str());
                }
            }
        }
    }
}

void log_load_context(const ::Ctx* c, uint64_t manager, uint32_t file_id_hint) {
    if (!c) return;
    NXLOG_W(kTag, "resource loading: regs x0=%llx x1=%llx x2=%llx x3=%llx x4=%llx x5=%llx x6=%llx x7=%llx",
            static_cast<unsigned long long>(c->x[0]), static_cast<unsigned long long>(c->x[1]),
            static_cast<unsigned long long>(c->x[2]), static_cast<unsigned long long>(c->x[3]),
            static_cast<unsigned long long>(c->x[4]), static_cast<unsigned long long>(c->x[5]),
            static_cast<unsigned long long>(c->x[6]), static_cast<unsigned long long>(c->x[7]));
    NXLOG_W(kTag, "resource loading: regs x8=%llx x9=%llx x10=%llx x11=%llx x12=%llx x13=%llx x14=%llx x15=%llx",
            static_cast<unsigned long long>(c->x[8]), static_cast<unsigned long long>(c->x[9]),
            static_cast<unsigned long long>(c->x[10]), static_cast<unsigned long long>(c->x[11]),
            static_cast<unsigned long long>(c->x[12]), static_cast<unsigned long long>(c->x[13]),
            static_cast<unsigned long long>(c->x[14]), static_cast<unsigned long long>(c->x[15]));
    NXLOG_W(kTag, "resource loading: regs x16=%llx x17=%llx x18=%llx x19=%llx x20=%llx x21=%llx x22=%llx x23=%llx",
            static_cast<unsigned long long>(c->x[16]), static_cast<unsigned long long>(c->x[17]),
            static_cast<unsigned long long>(c->x[18]), static_cast<unsigned long long>(c->x[19]),
            static_cast<unsigned long long>(c->x[20]), static_cast<unsigned long long>(c->x[21]),
            static_cast<unsigned long long>(c->x[22]), static_cast<unsigned long long>(c->x[23]));
    NXLOG_W(kTag, "resource loading: regs x24=%llx x25=%llx x26=%llx x27=%llx x28=%llx fp=%llx lr=%llx sp=%llx",
            static_cast<unsigned long long>(c->x[24]), static_cast<unsigned long long>(c->x[25]),
            static_cast<unsigned long long>(c->x[26]), static_cast<unsigned long long>(c->x[27]),
            static_cast<unsigned long long>(c->x[28]), static_cast<unsigned long long>(c->x[29]),
            static_cast<unsigned long long>(c->x[30]), static_cast<unsigned long long>(c->x[31]));

    const std::string x0_full = read_cstr(c->x[0], 512);
    if (x0_full.size() >= 8)
        NXLOG_W(kTag, "resource loading:   x0 full string: \"%s\"", x0_full.c_str());

    static constexpr struct { const char* name; int idx; bool always; } kProbes[] = {
        {"x0", 0, true}, {"x1", 1, true}, {"x2", 2, true}, {"x3", 3, true}, {"x4", 4, false}, {"x5", 5, false},
        {"x6", 6, false}, {"x7", 7, true}, {"x19", 19, true}, {"x20", 20, true}, {"x21", 21, true},
        {"x22", 22, false}, {"x23", 23, false}, {"x24", 24, false}, {"x25", 25, true}, {"x26", 26, false},
        {"x27", 27, false}, {"x28", 28, false}, {"fp", 29, false},
    };
    for (const auto& p : kProbes) probe_reg_ptr(p.name, c->x[p.idx], p.always);

    if (guest::ok(c->x[7], 32)) dump_hex_rows("x7", c->x[7], 128, true);
    if (guest::ok(c->x[21], 32)) dump_hex_rows("x21", c->x[21], 128, true);
    if (manager && guest::ok(manager, 0x300)) dump_hex_rows("manager", manager, 0x300, true);

    // Dump stack frame [sp .. sp + 0x200) and scan pointers for GT1G/RDB blobs, strings, or candidate resource records.
    const uint64_t sp = c->x[31];
    if (guest::ok(sp, 0x200)) {
        uint64_t stk[64]{};
        if (guest::read(sp, stk, sizeof stk)) {
            for (int i = 0; i < 64; i += 4) {
                NXLOG_W(kTag, "resource loading:   sp+0x%03x: %016llx %016llx %016llx %016llx",
                        i * 8, static_cast<unsigned long long>(stk[i]), static_cast<unsigned long long>(stk[i + 1]),
                        static_cast<unsigned long long>(stk[i + 2]), static_cast<unsigned long long>(stk[i + 3]));
            }
            std::vector<uint64_t> seen;
            int cand_records = 0;
            for (int i = 0; i < 64; ++i) {
                const uint64_t ptr = stk[i];
                if (!guest::ok(ptr, 64)) continue;
                if (ptr == c->x[0] || ptr == manager) continue;
                if (std::find(seen.begin(), seen.end(), ptr) != seen.end()) continue;
                if (seen.size() >= 24) break;
                seen.push_back(ptr);
                char lbl[32];
                std::snprintf(lbl, sizeof lbl, "sp[+0x%03x]", i * 8);
                if (probe_gt1g_blob(lbl, ptr)) continue;
                // Check if this stack pointer looks like a resource record (holds GT1G type 0xafbec60c or matching file_id).
                uint32_t rw[12]{};
                if (cand_records < 2 && guest::read(ptr, rw, sizeof rw)) {
                    bool looks_rec = (rw[2] == 0xafbec60cu);
                    if (!looks_rec && file_id_hint) {
                        for (int k = 0; k < 12; ++k)
                            if (rw[k] == file_id_hint) { looks_rec = true; break; }
                    }
                    if (looks_rec) {
                        ++cand_records;
                        NXLOG_W(kTag, "resource loading:   candidate record via %s=0x%llx (w0=%08x w1=%08x w2=%08x w3=%08x):",
                                lbl, static_cast<unsigned long long>(ptr), rw[0], rw[1], rw[2], rw[3]);
                        probe_resource_record(ptr);
                        continue;
                    }
                }
                const std::string s = read_cstr(ptr, 256);
                if (s.size() >= 6)
                    NXLOG_W(kTag, "resource loading:   %s=0x%llx str=\"%s\"", lbl, static_cast<unsigned long long>(ptr), s.c_str());
            }
        }
    }
}

void log_live_gauges() {
    const auto all = nxrt::gauge_read_all();
    std::string line = "gauges:";
    int count = 0;
    for (const auto& [name, val] : all) {
        if (val == 0) continue;
        const bool keep = name.rfind("nvn.", 0) == 0 || name.rfind("vk.", 0) == 0 ||
                          name.rfind("fs.", 0) == 0 || name.rfind("ipc.", 0) == 0 ||
                          name.rfind("mem.", 0) == 0 || name.rfind("kernel.", 0) == 0;
        if (!keep) continue;
        char tok[96];
        std::snprintf(tok, sizeof tok, " %s=%lld", name.c_str(), static_cast<long long>(val));
        if (line.size() + std::strlen(tok) > 160) {
            NXLOG_W(kTag, "resource loading: %s", line.c_str());
            line = "gauges:";
        }
        line += tok;
        ++count;
    }
    if (line.size() > 7) NXLOG_W(kTag, "resource loading: %s", line.c_str());
    if (!count) NXLOG_W(kTag, "resource loading: gauges: (none non-zero)");
}

void log_dep_failures() {
    const uint64_t a = g_dep_fail_a.load(std::memory_order_relaxed);
    const uint64_t b = g_dep_fail_b.load(std::memory_order_relaxed);
    NXLOG_W(kTag, "resource loading: dependency check failure exits: site 0x%llx=%llu, site 0x%llx=%llu",
            static_cast<unsigned long long>(kDepFailA), static_cast<unsigned long long>(a),
            static_cast<unsigned long long>(kDepFailB), static_cast<unsigned long long>(b));
    if (!a && !b) return;
    std::unique_lock<std::mutex> lk(g_dep_mu, std::try_to_lock);
    if (!lk.owns_lock()) return;
    const uint64_t n = std::min<uint64_t>(g_dep_seq, kDepRing);
    const uint64_t start = g_dep_seq - n;
    for (uint64_t i = start; i < g_dep_seq; ++i) {
        const DepFailEntry& e = g_dep_ring[static_cast<size_t>(i % kDepRing)];
        NXLOG_W(kTag, "resource loading:   depfail [tid %u] site=0x%llx x0=%llx x1=%llx x2=%llx x3=%llx lr=%llx",
                e.tid, static_cast<unsigned long long>(e.site), static_cast<unsigned long long>(e.x0),
                static_cast<unsigned long long>(e.x1), static_cast<unsigned long long>(e.x2),
                static_cast<unsigned long long>(e.x3), static_cast<unsigned long long>(e.lr));
    }
}

int note_dep_fail(::Ctx* c, uint64_t site, std::atomic<uint64_t>& ctr) {
    ctr.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock<std::mutex> lk(g_dep_mu, std::try_to_lock);
    if (lk.owns_lock() && c) {
        DepFailEntry& e = g_dep_ring[static_cast<size_t>(g_dep_seq++ % kDepRing)];
        e.site = site;
        e.tid = static_cast<uint32_t>(GetCurrentThreadId());
        e.x0 = c->x[0];
        e.x1 = c->x[1];
        e.x2 = c->x[2];
        e.x3 = c->x[3];
        e.lr = c->x[30];
    }
    return 0;
}
int hook_dep_fail_a(::Ctx* c, uint64_t, void*) { return note_dep_fail(c, kDepFailA, g_dep_fail_a); }
int hook_dep_fail_b(::Ctx* c, uint64_t, void*) { return note_dep_fail(c, kDepFailB, g_dep_fail_b); }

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
        log_multiline(gfx_arena_report());
        log_live_gauges();
        log_dep_failures();
        log_multiline(nvn::recent_allocs_report());
        log_multiline(services::romfs_recent_reads());
        {
            const auto files = diag_recent_files();
            if (!files.empty()) {
                NXLOG_W(kTag, "resource loading: recent fs files (%zu):", files.size());
                for (const std::string& f : files) NXLOG_W(kTag, "resource loading:   %s", f.c_str());
            }
        }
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
    const std::string name = name_of_verbose(c, record, manager);
    NXLOG_W(kTag, "resource loading: failed to create \"%s\" (type 0x%08x, record flags 0x%08x, manager state before it 0x%08x)",
            name.c_str(), type, flags, state_of(manager));
    if (g_ctx_dumps.fetch_add(1, std::memory_order_relaxed) < 4) {
        log_load_context(c, manager, 0);
        probe_resource_record(record);
    }
    return 0;
}

int load_failed(::Ctx* c, uint64_t manager, const char* path) {
    if (count_failure(c)) {
        const uint32_t file_id = static_cast<uint32_t>(c->x[1]);
        NXLOG_W(kTag, "resource loading: file %u (0x%x) failed (%s, manager state 0x%08x)", file_id, file_id, path, state_of(manager));
        if (g_ctx_dumps.fetch_add(1, std::memory_order_relaxed) < 4) log_load_context(c, manager, file_id);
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
    in.hooks.add_mid(in.base + kDepFailA, &hook_dep_fail_a);
    in.hooks.add_mid(in.base + kDepFailB, &hook_dep_fail_b);
    static std::once_flag once;
    std::call_once(once, [] { diag_add_report(&report); });
}

void remove() {
    g_failures = 0;
    g_ctx_dumps = 0;
    g_dep_fail_a = 0;
    g_dep_fail_b = 0;
}   // g_base stays: a loader thread may still be inside a hook

}  // namespace

std::string load_failures_report() { return report(); }

const Feature kLoadFailuresFeature = {.name = "load_failures", .install = &install, .remove = &remove};

}  // namespace nxrt::games::pkp
