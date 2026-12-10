#pragma once
// Host-memory ledger on Linux: the two terms and the limits of room.h from cgroup v2 and /proc. It measures; the
// arbiter (arbiter.h) admits allocations, runs the caches' reclaimers and learns the margin.
//  - envelope: every finite memory.max among this process's cgroup and its ancestors. On a discrete GPU it is the
//    term that binds. On a unified-memory GPU (DGX Spark, Jetson) the cgroup does not charge device allocations, so
//    the device memory the expert caches hold (device_held: the GPU tier's blocks and buffers) counts as used beside
//    memory.current: the GPU tier and the RAM cache come out of one envelope.
//  - system: MemAvailable less the floor. On a unified-memory GPU a device allocation comes out of the same DRAM
//    without being charged to the cgroup, so this term sees the GPU tier, the KV cache, the dense weights and pinned
//    buffers.
// floor = file reserve + margin + explicit reserve:
//  - file reserve (unified memory only): MemAvailable counts the server's own page cache as available, but the
//    kernel evicts it before it can touch the tier's pinned blocks. Keep the file pages the server holds when the
//    ledger first measures them, plus one page for every page the kernel read back after evicting it (a refault
//    means the file working set did not fit), bounded by the envelope-derived cap and decayed back toward the
//    measured baseline/live file pages over quiet intervals with no new refaults.
//  - margin: headroom for growth nobody accounts, at least the reserve and host.headroom_mib; the arbiter learns it.
//    The envelope keeps its own reserve: a memory.max already leaves the deployment's headroom out, and growth
//    outside the cgroup (CUDA graphs and pools on unified memory) does not count against it.
//  - explicit reserve: vram.reserve_mib on unified memory, which reserves the same DRAM.
// The GPU tier of a unified device receives the floor and keeps it, with the RAM cache's uncommitted slots, free.
//
// MemAvailable also overstates memory safely allocatable before global OOM in two Linux kernel ways (budget-linux.h):
//  - CmaFree is counted inside NR_FREE_PAGES (and thus MemAvailable), yet unmovable allocations (page tables, vmalloc,
//    GPU VM/HMM driver structures) cannot allocate from CMA.
//  - Watermark boosts raise every zone's min/low/high watermarks by up to 1.5 times its unboosted high watermark after
//    fragmenting allocations: this reduces MemAvailable's reclaimable terms and pushes min_wmark_pages above the
//    unboosted high watermark that totalreserve_pages deducted.
// Whoever takes memory up to the floor (the RAM cache's sizing/load/regrow/admissions, the GPU tier's growth, an
// allocation outside the caches) counts MemAvailable less CmaFree and at the full watermark boost, on both unified
// and discrete Linux hosts (whenever the system term binds, e.g. MemoryMax == MemTotal).
//
// A prefill reads rows of weights by index straight from the model's file mapping (token embeddings, DeepSeek-V4.1's
// Engram tables): their pages come into the page cache while it runs, charged to the cgroup, and they must stay there
// until the layer that reads them has run. File pages count as room (reclaimable_file, MemAvailable), so nothing
// kept room for them: in a full cgroup the kernel took the rows read ahead back before they were used, and the prefill
// read them again one synchronous fault at a time. The prefill's graph prices them (prefill_pages) before it runs; both
// terms hold that room from then until the first decode token, so the RAM cache gives it back at once at the prefill's
// start and takes it back at the first decode token.
#include "budget-linux.h"
#include "room.h"
#include <cstdint>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <fcntl.h>
#include <unistd.h>

struct ssd_host_ledger : ssd::host::ledger_terms {
    using room = ssd::host::room;
    // The files the ledger reads stay open: a cgroup or /proc file is generated again by every read from offset 0,
    // and opening one costs several times reading it (the RAM cache asks once or twice per layer and token). Copies
    // of a ledger share them.
    struct open_files {
        std::mutex mutex;
        std::map<std::string, int> fds;
        ~open_files() { for (const auto & f : fds) { close(f.second); } }
        bool read(const std::string & path, std::string & text) {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = fds.find(path);
            if (it == fds.end()) {
                const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0) { return false; }
                it = fds.emplace(path, fd).first;
            }
            text.clear();
            char buffer[4096];
            for (off_t at = 0;;) {
                const ssize_t n = pread(it->second, buffer, sizeof(buffer), at);
                if (n < 0) { close(it->second); fds.erase(it); return false; } // a removed cgroup: open again next time
                if (!n || text.size() > (1u << 20)) { break; }
                text.append(buffer, size_t(n));
                at += n;
            }
            return true;
        }
    };
    std::shared_ptr<open_files> files = std::make_shared<open_files>();
    // Tests inject their own files.
    using reader = std::function<bool(const std::string & path, std::string & text)>;
    reader read;
    bool get(const std::string & path, std::string & text) const { return read ? read(path, text) : files->read(path, text); }
    std::string cgroup;             // "/sys/fs/cgroup/<this process's cgroup>", empty when unknown
    // Unified memory: device memory the expert caches hold in this DRAM, which the cgroup does not charge. The
    // envelope counts it as used; MemAvailable already leaves it out.
    uint64_t device_held = 0;
    uint64_t page_size = 4096;
    bool file_measured = false;
    uint64_t file_baseline = 0;
    uint64_t file_last_refault_ns = 0;
    // Tests inject a monotonic clock (nanoseconds).
    std::function<uint64_t()> now_ns;
    static constexpr uint64_t file_decay_interval_ns = 30ull * 1000000000ull;
    static constexpr uint64_t file_reserve_floor_cap = uint64_t(512) << 20;
    static constexpr uint64_t file_reserve_max_cap = uint64_t(1024) << 20;

    static uint64_t monotonic_ns() noexcept {
        struct timespec ts = {};
        if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0 || ts.tv_sec < 0) { return 0; }
        return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
    }
    uint64_t clock_ns() const { return now_ns ? now_ns() : monotonic_ns(); }

    static bool decimal(const std::string & text, uint64_t & value) {
        if (text.empty()) { return false; }
        value = 0;
        for (const char c : text) {
            if (c < '0' || c > '9' || value > (UINT64_MAX - uint64_t(c - '0')) / 10) { return false; }
            value = value * 10 + uint64_t(c - '0');
        }
        return true;
    }
    static std::string first_token(const std::string & text) {
        const size_t begin = text.find_first_not_of(" \t\n");
        if (begin == std::string::npos) { return ""; }
        return text.substr(begin, text.find_first_of(" \t\n", begin) - begin);
    }
    // The value of `key` in "key value" lines (memory.stat, /proc/vmstat) or "key: value kB" lines (/proc/meminfo).
    static bool field(const std::string & text, const char * key, uint64_t & value) {
        const size_t length = std::strlen(key);
        for (size_t at = 0; at < text.size();) {
            const size_t end = std::min(text.find('\n', at), text.size());
            if (end - at > length && !text.compare(at, length, key) &&
                    (text[at + length] == ' ' || text[at + length] == ':')) {
                size_t begin = at + length + 1;
                while (begin < end && (text[begin] == ' ' || text[begin] == '\t')) { ++begin; }
                size_t stop = begin;
                while (stop < end && text[stop] >= '0' && text[stop] <= '9') { ++stop; }
                if (!decimal(text.substr(begin, stop - begin), value)) { return false; }
                if (text.compare(stop, 3, " kB") == 0) {
                    if (value > UINT64_MAX / 1024) { return false; }
                    value *= 1024;
                }
                return true;
            }
            at = end + 1;
        }
        return false;
    }

    // This process's cgroup v2 directory (from /proc/self/cgroup) and the page size. The arbiter calls it once.
    void locate() {
        const long page = sysconf(_SC_PAGESIZE);
        page_size = page > 0 ? uint64_t(page) : 4096;
        std::string groups;
        cgroup.clear();
        if (!get("/proc/self/cgroup", groups)) { return; }
        for (size_t at = 0; at < groups.size();) {
            const size_t end = std::min(groups.find('\n', at), groups.size());
            if (!groups.compare(at, 3, "0::")) { cgroup = "/sys/fs/cgroup" + groups.substr(at + 3, end - at - 3); return; }
            at = end + 1;
        }
    }
    // Whether no ancestor of this process's cgroup has a finite memory.max: an unreadable envelope is then no limit,
    // not a missing one. False when the cgroup is unknown or a memory.max below the root cannot be read.
    bool unbounded() const {
        if (cgroup.empty()) { return false; }
        const std::string root = "/sys/fs/cgroup";
        for (std::string path = cgroup, text; path.size() >= root.size();) {
            if (!get(path + "/memory.max", text)) { return path == root || path == root + "/"; }
            if (first_token(text) != "max") { return false; }
            const auto slash = path.find_last_of('/');
            if (slash == std::string::npos) { break; }
            path.resize(slash);
        }
        return true;
    }

    // MemAvailable less CmaFree from /proc/meminfo text.
    static bool usable_memory_available(const std::string & text, uint64_t & bytes) {
        if (!field(text, "MemAvailable", bytes)) { return false; }
        const uint64_t cma = ssd_memory_boost::cma_free(text);
        bytes -= std::min(bytes, cma);
        return true;
    }
    // File-cache bytes counted in MemAvailable (Active(file) + Inactive(file)). Falls back to
    // UINT64_MAX conservatively if those lines are absent from /proc/meminfo.
    static uint64_t meminfo_reclaimable_file(const std::string & text) {
        uint64_t active = 0, inactive = 0;
        if (field(text, "Active(file)", active) && field(text, "Inactive(file)", inactive)) {
            return ssd::host::add(active, inactive);
        }
        return UINT64_MAX;
    }
    // MemAvailable less CmaFree from /proc/meminfo.
    bool memory_available(uint64_t & bytes, uint64_t * reclaimable = nullptr) const {
        std::string text;
        if (!get("/proc/meminfo", text) || !usable_memory_available(text, bytes)) { return false; }
        if (reclaimable) { *reclaimable = meminfo_reclaimable_file(text); }
        return true;
    }
    // MemAvailable less CmaFree as it reads at every zone's largest watermark boost (including boosted min-watermark
    // excess above unboosted WMARK_HIGH), from the same /proc/meminfo, and what that keeps back (headroom). Applies
    // on both unified and discrete Linux hosts. An unreadable /proc/zoneinfo or boost factor keeps nothing extra back.
    bool memory_available_at_full_boost(uint64_t & bytes, uint64_t & headroom, uint64_t * reclaimable = nullptr) const {
        std::string text, zones, factor;
        headroom = 0;
        if (!get("/proc/meminfo", text) || !usable_memory_available(text, bytes)) { return false; }
        if (reclaimable) { *reclaimable = meminfo_reclaimable_file(text); }
        if (get("/proc/zoneinfo", zones) && get("/proc/sys/vm/watermark_boost_factor", factor)) {
            const uint64_t drop = ssd_memory_boost::headroom(text, zones, factor, page_size);
            const uint64_t excess = ssd_memory_boost::min_watermark_excess(text, zones, factor, page_size);
            headroom = std::min(bytes, ssd::host::add(drop, excess));
        }
        bytes -= headroom;
        return true;
    }
    // The envelope: every finite memory.max ancestor must keep the reserve and the open prefill's pages free after
    // `extra`, the device memory the caches hold on unified memory counted as used beside memory.current. Unreadable
    // controller files below the root disable the term (and with it RAM cache admission) conservatively. The limits
    // are the same memory.max ancestors holding `extra` alone, file pages counted as use unless the LRU counts as
    // headroom; with none finite, nothing limits.
    void cgroup_term(uint64_t extra, room & r) const {
        if (cgroup.empty()) { return; }
        const size_t root = std::strlen("/sys/fs/cgroup");
        std::string path = cgroup, text;
        bool bounded = false;
        uint64_t missing = 0, spare = UINT64_MAX, lacking = 0;
        while (path.size() >= root) {
            const std::string maximum = get(path + "/memory.max", text) ? first_token(text) : "";
            if (maximum.empty()) {
                // The cgroup-v2 root has no memory.max.
                if (path != "/sys/fs/cgroup" && path != "/sys/fs/cgroup/") { return; }
            } else if (maximum != "max") {
                bounded = true;
                uint64_t limit = 0, used = 0;
                if (!decimal(maximum, limit) || !get(path + "/memory.current", text) || !decimal(first_token(text), used)) { return; }
                uint64_t charged = used; // the limits' use
                if (reclaimable_file || prefill_pages) {
                    // File-backed page cache is reclaimable before anonymous memory (dirty pages may first need
                    // writeback). With reclaimable_file both LRU lists count as headroom, and the open prefill's
                    // pages are required beside the reserve whether they have come in yet or not. Without it file
                    // pages are use, except up to the prefill's pages: those are the ones it holds room for (or
                    // pages the kernel takes back to make that room), not more use. Unreadable stats fail closed.
                    uint64_t active = 0, inactive = 0;
                    if (!get(path + "/memory.stat", text) || !field(text, "active_file", active) ||
                            !field(text, "inactive_file", inactive)) { return; }
                    const uint64_t file = ssd::host::add(active, inactive);
                    used -= std::min(used, reclaimable_file ? file : std::min(file, prefill_pages));
                    if (reclaimable_file) { charged = used; }
                }
                bound(limit, ssd::host::add(used, device_held), ssd::host::add(ssd::host::add(reserve, prefill_pages), extra),
                    missing, spare);
                lacking = std::max(lacking, lack(limit, ssd::host::add(charged, device_held), extra));
            }
            const size_t slash = path.find_last_of('/');
            if (slash == std::string::npos) { break; }
            path.resize(slash);
        }
        if (bounded) { set_envelope(missing, spare, r); }
        set_limits(lacking, r);
    }
    // full_boost: the system term counts MemAvailable at the full watermark boost, for memory about to be taken up
    // to the floor (the arbiter's take and make_room). The RAM cache's per-layer guard reads MemAvailable as it is:
    // it commits only the slots whose room the tier keeps free as the cache's demand, with the boost headroom beside
    // it. MemAvailable counts page cache as available, so the open prefill's pages are required beside the floor, as
    // in the envelope.
    room measure(uint64_t extra, bool full_boost = false) const {
        room r;
        cgroup_term(extra, r);
        uint64_t available = 0, headroom = 0, reclaimable = 0;
        if (full_boost ? memory_available_at_full_boost(available, headroom, &reclaimable)
                       : memory_available(available, &reclaimable)) {
            system_term(available, headroom, extra, r);
            r.reclaimable_file = reclaimable;
        }
        return r;
    }

    // The server's file pages and refault count: its cgroup's memory.stat, else the system's counters.
    bool file_working_set(uint64_t & file, uint64_t & refault) const {
        std::string text;
        if (!cgroup.empty() && get(cgroup + "/memory.stat", text) && field(text, "file", file) &&
                field(text, "workingset_refault_file", refault)) { return true; }
        uint64_t pages = 0;
        if (get("/proc/vmstat", text) && field(text, "nr_file_pages", pages) && field(text, "workingset_refault_file", refault)) {
            file = pages > UINT64_MAX / page_size ? UINT64_MAX : pages * page_size;
            return true;
        }
        return false;
    }
    // Tightest finite memory envelope (MemTotal and finite cgroup memory.max ancestors) used to bound file_reserve.
    uint64_t file_reserve_cap() const {
        uint64_t envelope = UINT64_MAX;
        std::string text;
        uint64_t mem_total = 0;
        if (get("/proc/meminfo", text) && field(text, "MemTotal", mem_total)) {
            envelope = std::min(envelope, mem_total);
        }
        if (!cgroup.empty()) {
            const size_t root = std::strlen("/sys/fs/cgroup");
            std::string path = cgroup;
            while (path.size() >= root) {
                const std::string maximum = get(path + "/memory.max", text) ? first_token(text) : "";
                uint64_t limit = 0;
                if (!maximum.empty() && maximum != "max" && decimal(maximum, limit)) {
                    envelope = std::min(envelope, limit);
                }
                const size_t slash = path.find_last_of('/');
                if (slash == std::string::npos) { break; }
                path.resize(slash);
            }
        }
        if (envelope == UINT64_MAX) { return file_reserve_floor_cap; }
        const uint64_t small_host_cap = std::min(file_reserve_floor_cap, envelope / 16);
        return std::min(file_reserve_max_cap, std::max(small_host_cap, envelope / 64));
    }
    // Unified memory: measures the file reserve the first time (clamped to file_reserve_cap), adds refaults since
    // up to the cap, and halves excess above max(file_baseline, file) per 30 s quiet interval without new refaults.
    // True when file_reserve changed.
    bool update_file_reserve() {
        if (!unified) { return false; }
        uint64_t file = 0, refault = 0;
        if (!file_working_set(file, refault)) { return false; }
        const uint64_t cap = file_reserve_cap();
        const uint64_t now = clock_ns();
        uint64_t next = std::min(file_reserve, cap);
        if (!file_measured) {
            file_baseline = std::min(file, cap);
            next = std::max(next, file_baseline);
            file_last_refault_ns = now;
            file_measured = true;
        } else if (refault > refaults) {
            const uint64_t delta = (refault - refaults) > UINT64_MAX / page_size
                ? UINT64_MAX : (refault - refaults) * page_size;
            next = std::min(ssd::host::add(next, delta), cap);
            file_last_refault_ns = now;
        } else {
            const uint64_t target = std::min(std::max(file_baseline, file), cap);
            if (next <= target) {
                file_last_refault_ns = now;
            } else if (now >= file_last_refault_ns && now - file_last_refault_ns >= file_decay_interval_ns) {
                const uint64_t intervals = (now - file_last_refault_ns) / file_decay_interval_ns;
                uint64_t excess = next - target;
                if (intervals >= 64) {
                    excess = 0;
                } else {
                    excess >>= intervals;
                    if (excess < page_size) { excess = 0; }
                }
                next = target + excess;
                file_last_refault_ns += intervals * file_decay_interval_ns;
            }
        }
        refaults = refault;
        if (next == file_reserve) { return false; }
        file_reserve = next;
        ++file_updates;
        return true;
    }
};
