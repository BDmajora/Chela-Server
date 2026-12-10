// SPDX-License-Identifier: Apache-2.0
#pragma once
// Room in this machine's DRAM for `extra` more bytes, the same arithmetic on every OS. Two terms size the expert
// caches:
//  - envelope: every finite limit on this process's memory (Linux: memory.max of its cgroup and every ancestor;
//    macOS and Windows: a job limit, host.budget_mib or the machine's physical memory) keeps the reserve and the open
//    prefill's pages free after `extra`. The tightest limit binds.
//  - system: the memory a new allocation may take (Linux: MemAvailable) keeps the floor and the open prefill's pages
//    free after `extra`.
// The limits themselves answer for every other allocation, which the run needs: whether each finite limit holds
// `extra` at all, with nothing kept beside it. Refusing such an allocation ends the run, so the reserve, the floor
// and the memory available now, which only trade cache size for the room others keep, never refuse it.
// The ledgers read the limits and the available memory (ledger.h on Linux, ledger-native.h elsewhere); the arbiter
// (arbiter.h) admits allocations and runs the caches' reclaimers with what they measure.
#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace ssd { namespace host {

inline uint64_t add(uint64_t a, uint64_t b) noexcept { return b > UINT64_MAX - a ? UINT64_MAX : a + b; }

enum room_state { room_ok, room_pressure, room_unreadable };

struct room {
    // The envelope term (named for Linux, where it is the cgroup). A term that cannot be read does not bind; the
    // arbiter and the RAM cache refuse to admit under an unreadable envelope themselves.
    room_state cgroup = room_unreadable;
    uint64_t cgroup_shortage = 0, cgroup_surplus = 0;
    bool system = false; // the available memory was read
    // available: what a new allocation may take, less boost_headroom when measured at the full watermark boost
    uint64_t available = 0, floor = 0, system_shortage = 0, system_surplus = 0, boost_headroom = 0;
    // File-cache bytes currently counted inside `available` (macOS: max(0, file - filecache_min) * page_size;
    // Linux: Active(file) + Inactive(file) from /proc/meminfo; Windows: UINT64_MAX for standby list).
    uint64_t reclaimable_file = 0;
    [[nodiscard]] bool fits() const noexcept { return !cgroup_shortage && !system_shortage; }
    [[nodiscard]] uint64_t shortage() const noexcept { return std::max(cgroup_shortage, system_shortage); }
    // What both readable terms leave; UINT64_MAX when neither binds.
    [[nodiscard]] uint64_t surplus() const noexcept {
        if (!fits()) { return 0; }
        uint64_t value = UINT64_MAX;
        if (cgroup != room_unreadable) { value = std::min(value, cgroup_surplus); }
        if (system) { value = std::min(value, system_surplus); }
        return value;
    }
    // What this process's own envelope leaves (keeping the reserve free), ignoring transient system-wide
    // memory pressure above the floor. On an unbounded host with no finite envelope (Linux without a cgroup
    // memory.max), falls back to available memory; when the envelope is unreadable, falls back to surplus().
    [[nodiscard]] uint64_t envelope_surplus() const noexcept {
        if (cgroup != room_unreadable) { return cgroup_surplus; }
        if (limits == room_ok && system) { return available; }
        return surplus();
    }
    // The limits themselves: room_ok when every finite limit holds `extra` (also when none applies), room_pressure
    // with what the tightest one lacks, room_unreadable when a limit that applies cannot be read.
    room_state limits = room_unreadable;
    uint64_t limits_shortage = 0;
    // Whether an allocation of `extra` bytes the run needs may go ahead: the limits were read and none lacks room for
    // it. Nothing asked for is never short: a shortage must not stop a run over memory it already holds.
    [[nodiscard]] bool within_limits(uint64_t extra) const noexcept {
        return limits != room_unreadable && (!extra || limits == room_ok);
    }
};

// The GPUs this process allocates device memory on, by PCI address (bus << 16 | device << 8 | function; the domain
// is not compared). The Windows ledger reads the video memory of these discrete adapters only: on another one the
// process holds nothing and allocates nothing, and on an idle one a read can take 0.1 to 1 s (a laptop's discrete GPU
// beside the integrated one the process runs on). A GPU in use whose address is unknown makes every discrete adapter
// count, as all() does, the native reads' default for a caller that names no set.
struct gpu_set {
    uint32_t address[16] = {};
    uint32_t count = 0;
    bool every = false;
    static gpu_set all() noexcept { gpu_set set; set.every = true; return set; }
    [[nodiscard]] bool empty() const noexcept { return !every && !count; }
    [[nodiscard]] bool has(uint32_t value) const noexcept {
        return every || std::find(address, address + count, value) != address + count;
    }
    void add(uint32_t value) noexcept {
        if (has(value)) { return; }
        if (count == 16) { every = true; return; }
        address[count++] = value;
    }
    void add(const gpu_set & other) noexcept {
        every = every || other.every;
        for (uint32_t i = 0; i < other.count; ++i) { add(other.address[i]); }
    }
    // ggml's device id, "domain:bus:device.function" in hex; a missing or unparsable one is an unknown address.
    void add_pci(const char * bus_id) noexcept {
        unsigned domain = 0, bus = 0, device = 0, function = 0;
        if (!bus_id || std::sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4 ||
                bus > 0xff || device > 0x1f || function > 7) {
            every = true;
            return;
        }
        add(bus << 16 | device << 8 | function);
    }
};

// What both ledgers hold and compute; each adds only where its numbers come from.
struct ledger_terms {
    bool unified = false;            // the GPU allocates out of this DRAM
    bool reclaimable_file = false;   // the envelope counts the file LRU as headroom (Linux)
    uint64_t reserve = 512ull << 20; // what the caches leave free under every envelope
    uint64_t margin = 512ull << 20;  // the floor's headroom for growth nobody accounts; the arbiter learns it
    uint64_t explicit_reserve = 0;   // vram.reserve_mib where the GPU shares the DRAM
    // The open prefill's file pages (the weight rows its graph gathers), held in both terms until the first decode.
    uint64_t prefill_pages = 0;
    // Unified memory on Linux (ledger.h): the server's file pages the floor keeps, grown by refaults.
    uint64_t file_reserve = 0, refaults = 0, file_updates = 0;
    // The GPUs the process's contexts allocate on (context_client::use_gpu); only the Windows ledger reads it.
    gpu_set gpus;

    [[nodiscard]] uint64_t floor() const noexcept { return add(add(file_reserve, margin), explicit_reserve); }

    // What one finite limit lacks for `required` more bytes beside `used`; 0 when they fit.
    static uint64_t lack(uint64_t limit, uint64_t used, uint64_t required) noexcept {
        if (used >= limit) { return add(used - limit, required); }
        return required > limit - used ? required - (limit - used) : 0;
    }
    // One finite limit of the envelope: what `used` leaves for `required` more bytes, folded into the tightest so far.
    static void bound(uint64_t limit, uint64_t used, uint64_t required, uint64_t & missing, uint64_t & spare) noexcept {
        const uint64_t deficit = lack(limit, used, required);
        missing = std::max(missing, deficit);
        spare = std::min(spare, deficit ? uint64_t(0) : limit - used - required);
    }
    // The envelope term from its limits' folded shortage and spare.
    static void set_envelope(uint64_t missing, uint64_t spare, room & r) noexcept {
        r.cgroup = missing ? room_pressure : room_ok;
        r.cgroup_shortage = missing;
        r.cgroup_surplus = missing ? 0 : spare;
    }
    // The limits from what the tightest one lacks (lack() folded with max; 0 when none applies).
    static void set_limits(uint64_t lacking, room & r) noexcept {
        r.limits = lacking ? room_pressure : room_ok;
        r.limits_shortage = lacking;
    }
    // The system term from the memory available to a new allocation (less `headroom` at the full boost).
    void system_term(uint64_t available, uint64_t headroom, uint64_t extra, room & r) const noexcept {
        r.system = true;
        r.available = available;
        r.boost_headroom = headroom;
        r.floor = floor();
        const uint64_t need = add(add(r.floor, prefill_pages), extra);
        r.system_shortage = need > available ? need - available : 0;
        r.system_surplus = available > need ? available - need : 0;
    }
};

}} // namespace ssd::host
