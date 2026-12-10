// SPDX-License-Identifier: Apache-2.0
#include "../../ggml/src/ggml-ssd/host/arbiter.h"
#include "../../ggml/src/ggml-ssd/host/expert-cache.h"
#include "../../ggml/src/ggml-ssd/host/ledger.h"
#include "ssd/ple-warmer.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace ssd::host;
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
static void require(bool value, const char * why) { if (!value) { throw std::runtime_error(why); } }
template<class F> static void must_throw(F f, const char * why) {
    bool threw = false; try { f(); } catch (const std::exception &) { threw = true; }
    require(threw, why);
}
template<class T> static T checked(ssd::result<T> value) {
    if (!value) { throw std::runtime_error(value.error); }
    return std::move(value.value);
}
static void checked(ssd::result<void> value) { if (!value) { throw std::runtime_error(value.error); } }
// Tests adapt result/status explicitly; product code never receives these
// throwing helpers.
struct checked_client {
    std::unique_ptr<context_client> raw;
    explicit checked_client(std::unique_ptr<context_client> value) : raw(std::move(value)) {}
    void configure(const client_config & c) { checked(raw->configure(c)); }
    snapshot state() const { return checked(raw->state()); }
    void set_prefill_pages(uint64_t p) { checked(raw->set_prefill_pages(p)); }
    void use_gpu(const char * id) { checked(raw->use_gpu(id)); }
    void clear_prefill_pages() { checked(raw->clear_prefill_pages()); }
    room measure(uint64_t x, bool full = false) const { return checked(raw->measure(x, full)); }
    room project_decode_capacity(uint64_t x = 0, bool full = false) const { return checked(raw->project_decode_capacity(x, full)); }
    void set_reclaimer(const actions & a) { checked(raw->set_reclaimer(a)); }
    void clear_reclaimer() { raw->clear_reclaimer(); }
    allocation_ticket take(uint64_t h, uint64_t d = 0, requester who = requester::outside, bool finite = false,
            allocation_class kind = allocation_class::external) {
        auto out = raw->take(h, d, who, finite, kind);
        if (!out && out.code == ssd::status::invalid) { throw std::runtime_error(out.error); }
        return std::move(out.value);
    }
    bool update_file_reserve() { return checked(raw->update_file_reserve()); }
    void begin_interval(uint64_t h) { checked(raw->begin_interval(h)); }
    bool end_interval(bool consecutive, uint64_t h, uint64_t & unknown) { return checked(raw->end_interval(consecutive, h, unknown)); }
    void close() { raw->close(); }
};
struct test_owner {
    std::shared_ptr<process_arbiter> raw;
    explicit test_owner(process_arbiter::reader reader) : raw(std::make_shared<process_arbiter>(std::move(reader))) {}
    std::unique_ptr<checked_client> make_client() {
        return std::make_unique<checked_client>(checked(raw->make_client()));
    }
};
struct files {
    std::atomic<uint64_t> limit{8*GiB}, current{GiB}, available{8*GiB}, file{0}, refault{0};
    std::atomic<bool> readable{true};
    std::atomic<bool> fail_usage{false};
    mutable std::atomic<uint64_t> reads{0};
    bool read(const std::string & path, std::string & text) const {
        ++reads;
        if (!readable) { return false; }
        if (path == "/proc/self/cgroup") { text = "0::/fixture\n"; }
        else if (path == "/sys/fs/cgroup/fixture/memory.max") { text = std::to_string(limit.load()); }
        else if (path == "/sys/fs/cgroup/fixture/memory.current") {
            if (fail_usage) { return false; }
            text = std::to_string(current.load());
        }
        else if (path == "/sys/fs/cgroup/fixture/memory.stat") {
            text = "active_file 0\ninactive_file 0\nfile " + std::to_string(file.load()) +
                "\nworkingset_refault_file " + std::to_string(refault.load()) + "\n";
        } else if (path == "/proc/meminfo") { text = "MemAvailable: " + std::to_string(available.load()/1024) + " kB\n"; }
        else { return false; }
        return true;
    }
    process_arbiter::reader reader() { return [this](const std::string & path, std::string & out) { return read(path, out); }; }
};
struct barrier {
    std::mutex mutex; std::condition_variable changed;
    unsigned count, generation = 0;
    explicit barrier(unsigned n) : count(n), original(n) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex); const auto old = generation;
        if (!--count) { ++generation; count = original; changed.notify_all(); }
        else { changed.wait(lock, [&] { return generation != old; }); }
    }
  private: const unsigned original;
};
static client_config config(bool unified = false) { client_config c; c.unified = unified; return c; }
static void equal_room(const room & a, const room & b) {
    require(int(a.cgroup) == int(b.cgroup) && a.cgroup_shortage == b.cgroup_shortage &&
        a.cgroup_surplus == b.cgroup_surplus && a.system == b.system && a.available == b.available &&
        a.floor == b.floor && a.system_shortage == b.system_shortage && a.system_surplus == b.system_surplus &&
        a.boost_headroom == b.boost_headroom && a.reclaimable_file == b.reclaimable_file &&
        a.fits() == b.fits() && a.surplus() == b.surplus(), "one-client equation changed");
}
// One client measures what the ledger measures over the same files, with the open prefill's pages, the file
// reserve and the margin the client set.
static void serial_equivalence() {
    files f; auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client();
    must_throw([&] { auto t = a->take(1); }, "unconfigured client admitted");
    a->configure(config(true)); a->configure(config(true));
    ssd_host_ledger old; old.read = f.reader(); old.cgroup = "/sys/fs/cgroup/fixture";
    old.unified = true; old.reserve = old.margin = 512*MiB; old.reclaimable_file = true;
    old.page_size = uint64_t(sysconf(_SC_PAGESIZE));
    for (const uint64_t pages : {uint64_t(0), GiB, 3*GiB}) {
        a->set_prefill_pages(pages); old.prefill_pages = pages;
        for (const uint64_t extra : {uint64_t(0), GiB, 7*GiB}) {
            equal_room(a->measure(extra), old.measure(extra));
            equal_room(a->measure(extra, true), old.measure(extra, true));
        }
    }
    a->clear_prefill_pages(); old.prefill_pages = 0;
    f.file = 256*MiB; f.refault = 7;
    require(a->update_file_reserve() == old.update_file_reserve(), "first file reserve changed");
    f.refault = 10;
    require(a->update_file_reserve() == old.update_file_reserve(), "refault growth changed");
    require(a->state().file_reserve == old.file_reserve, "refault reserve differs");
    a->begin_interval(GiB);
    f.available -= 2*GiB; uint64_t x = 0;
    require(a->end_interval(true, GiB, x) && x == 2*GiB && a->state().margin == 2*GiB, "serial interval changed");
    old.margin = 2*GiB;
    f.readable = false; equal_room(a->measure(1), old.measure(1));
    require(!a->take(1), "unreadable budget admitted real allocation");
}
static void holds_and_pending() {
    files f; auto owner = std::make_shared<test_owner>(f.reader());
    auto a = owner->make_client(), b = owner->make_client(); a->configure(config()); b->configure(config());
    a->set_prefill_pages(GiB); b->set_prefill_pages(2*GiB);
    require(a->state().all_prefill_pages == 3*GiB, "holds were not summed");
    const auto before = b->measure(0);
    require(a->project_decode_capacity().cgroup_surplus == before.cgroup_surplus + GiB, "projection omitted wrong hold");
    require(b->measure(0).cgroup_surplus == before.cgroup_surplus, "projection mutated published hold");
    a->clear_prefill_pages(); require(b->state().all_prefill_pages == 2*GiB, "A cleared B hold");
    b->set_prefill_pages(GiB); b->set_prefill_pages(GiB);
    require(b->state().all_prefill_pages == GiB, "repeated hold added");
    b->set_prefill_pages(9*GiB);
    require(!b->take(1, 0, requester::ram_cache, false, allocation_class::tracked) && b->state().prefill_pages == 9*GiB,
        "refusal lost prefill hold");
    // A hold sizes the caches; an allocation the run needs goes ahead within the limits.
    { auto needed = b->take(1); require(bool(needed), "a prefill hold refused an allocation the run needs"); }
    require(bool(b->take(0)), "a shortage refused a take of nothing");
    b->clear_prefill_pages(); f.limit = 2*GiB; f.current = 0; f.available = 2*GiB;
    auto t = a->take(GiB); require(bool(t), "first take failed");
    require(!b->take(GiB, 0, requester::ram_cache, false, allocation_class::tracked) && !b->take(GiB + 1),
        "unmaterialized allocation granted twice");
    require(a->state().pending_bytes == GiB && a->state().granted == GiB, "pending/grant not published");
    allocation_ticket moved = std::move(t); require(!t && bool(moved), "ticket move failed");
    moved.cancel(); moved.commit(); require(a->state().pending_bytes == 0 && a->state().granted == 0, "cancel did not roll back");
    auto committed = b->take(GiB); f.current = GiB; f.available = GiB; committed.commit();
    require(!a->take(GiB + 1) && b->state().pending_bytes == 0 && b->state().granted == GiB, "commit lost OS accounting");
    a->set_prefill_pages(UINT64_MAX); require(!b->take(1), "saturated holds admitted");
    a->clear_prefill_pages(); a->close(); require(b->state().all_prefill_pages == 0, "close left peer hold");
    must_throw([&] { a->measure(0); }, "closed client remained live");
}
static void races_and_reclaim() {
    files f; f.limit = f.available = 2*GiB; f.current = 0;
    auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(), b = owner->make_client();
    a->configure(config(true)); b->configure(config(true));
    barrier ready(2), held(2); std::atomic<unsigned> granted{0};
    // Two of these exceed the limit itself, so neither rule admits both.
    auto run = [&](checked_client & client) { ready.wait(); auto t = client.take(GiB + MiB); granted += bool(t); held.wait(); };
    std::thread ta(run, std::ref(*a)), tb(run, std::ref(*b)); ta.join(); tb.join();
    require(granted == 1 && a->state().pending_bytes == 0, "barrier race over-admitted");
    require(!a->take(UINT64_MAX, 1), "DRAM overflow admitted");
    std::vector<int> order;
    actions reclaim;
    reclaim.collect_deferred = [&] { (void)b->state(); order.push_back(1); };
    reclaim.reclaim_tier = [&](uint64_t) { (void)a->measure(0); order.push_back(2); f.available = GiB; return true; };
    reclaim.reclaim_cache = [&](uint64_t) { (void)b->state(); order.push_back(3); f.current = 0; return true; };
    a->set_reclaimer(reclaim);
    must_throw([&] { a->set_reclaimer(reclaim); }, "a second reclaimer replaced the context's");
    // A take that fits measures once and asks nothing.
    auto fits = a->take(256*MiB); require(bool(fits) && order.empty(), "a fitting take ran the reclaimer");
    fits.cancel();
    // Every take of the context runs its reclaimer, in order, without naming it; a peer's take runs none.
    f.current = 2*GiB; f.available = 0;
    require(!b->take(256*MiB) && order.empty(), "a peer's take ran this context's reclaimer");
    auto ticket = a->take(256*MiB);
    require(bool(ticket) && order == std::vector<int>({1,2,3}), "reclaim order or unlocked reentry changed");
    ticket.cancel();
    // The RAM cache's own growth asks only the RAM cache (the system term stays short); the GPU tier's growth
    // asks nothing.
    order.clear(); f.current = 2*GiB; f.available = 0;
    require(!a->take(256*MiB, 0, requester::ram_cache, false, allocation_class::tracked) &&
        order == std::vector<int>({3}), "the RAM cache's growth asked the GPU tier");
    order.clear(); f.current = 2*GiB; f.available = 0;
    require(!a->take(0, 256*MiB, requester::gpu_tier, false, allocation_class::tracked) && order.empty(),
        "the GPU tier's growth ran the reclaimer");
    a->clear_reclaimer();
    require(!a->take(256*MiB) && order.empty(), "a cleared reclaimer still ran");
    f.current = 0; f.available = 2*GiB;
    auto changed = config(true); changed.margin_bytes = GiB;
    must_throw([&] { a->configure(changed); }, "client changed immutable config");
    auto c = owner->make_client(); must_throw([&] { c->configure(config(false)); }, "incompatible physical domain admitted");
}
static void process_reserves_and_rollback() {
    files f; auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(), b = owner->make_client();
    auto ca = config(true), cb = config(true);
    ca.margin_bytes = GiB; ca.explicit_reserve_bytes = 256*MiB;
    cb.reserve_bytes = GiB; cb.margin_bytes = 2*GiB; cb.explicit_reserve_bytes = 512*MiB;
    a->configure(ca); b->configure(cb);
    require(a->state().reserve == GiB && a->state().margin == 2*GiB && a->state().explicit_reserve == 512*MiB,
        "common reserves were added instead of applied once");
    try { auto t = a->take(MiB); require(bool(t), "exception setup take failed"); throw std::bad_alloc(); }
    catch (const std::bad_alloc &) {}
    require(a->state().pending_bytes == 0 && a->state().granted == 0, "exception leaked a pending grant");
    a->close(); b->close(); auto next = owner->make_client();
    must_throw([&] { next->configure(config(false)); }, "physical budget domain changed after close");
    next->configure(config(true));
    require(next->state().reserve == 512*MiB && next->state().margin == 2*GiB && next->state().explicit_reserve == 0,
        "reserve release or monotonic margin changed");
}
static void interval_isolation_and_close() {
    files f; auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(), b = owner->make_client();
    a->configure(config(true)); b->configure(config(true));
    a->begin_interval(0); b->begin_interval(0); f.available -= 2*GiB; uint64_t untracked = 99;
    require(!a->end_interval(true, 0, untracked) && !untracked, "A learned B overlap");
    require(!b->end_interval(true, 0, untracked) && a->state().overlap_skips == 1 && b->state().overlap_skips == 1, "intervals were mixed");
    a->begin_interval(0); b->set_prefill_pages(1);
    require(!a->end_interval(true, 0, untracked) && a->state().overlap_skips == 2, "peer hold did not invalidate sample");
    b->clear_prefill_pages(); a->begin_interval(0);
    auto t = a->take(256*MiB); f.available -= 256*MiB; t.commit();
    require(!a->end_interval(true, 0, untracked) && untracked == 0, "own grant was learned as driver growth");
    auto pending = b->take(1); require(bool(pending), "close setup failed");
    std::promise<void> started; std::atomic<bool> closed{false};
    std::thread closer([&] { started.set_value(); b->close(); closed = true; }); started.get_future().wait();
    // Wait for the actual closing flag, rather than asserting elapsed sleeps.
    for (;;) {
        try { (void)b->state(); std::this_thread::yield(); }
        catch (const std::runtime_error &) { break; }
    }
    require(!closed, "close returned with pending allocation");
    pending.cancel(); closer.join(); require(closed, "close did not finish after ticket cancellation");
    require(a->state().pending_bytes == 0, "closed client left process pending");
}
static void close_waits_for_reclaimer() {
    files f; f.current = f.limit.load(); f.available = 0;
    auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(), b = owner->make_client();
    a->configure(config(true)); b->configure(config(true));
    std::promise<void> entered, release; auto proceed = release.get_future();
    actions reclaim;
    reclaim.collect_deferred = [&] { entered.set_value(); proceed.wait(); };
    reclaim.reclaim_tier = [](uint64_t) { return false; };
    std::atomic<bool> rejected{false}, closed{false};
    a->set_reclaimer(reclaim);
    std::thread worker([&] {
        try { auto t = a->take(1); }
        catch (const std::runtime_error &) { rejected = true; }
    });
    entered.get_future().wait();
    (void)b->measure(0); // a blocked user callback cannot own the arbiter mutex
    std::thread closer([&] { a->close(); closed = true; });
    for (;;) {
        try { (void)a->state(); std::this_thread::yield(); }
        catch (const std::runtime_error &) { break; }
    }
    const bool waited = !closed.load(); release.set_value(); worker.join(); closer.join();
    require(waited && rejected && closed, "close did not wait for an active reclaimer");
    // Clearing the reclaimer drops it at once, so later takes run none, and waits for a reclaim still running on
    // another thread.
    std::promise<void> slow_entered, resume; auto go = resume.get_future(); std::atomic<int> calls{0};
    actions slow;
    slow.reclaim_cache = [&](uint64_t) { if (!calls++) { slow_entered.set_value(); go.wait(); } return false; };
    b->set_reclaimer(slow);
    std::atomic<bool> cleared{false};
    std::thread taker([&] { auto t = b->take(1); });
    slow_entered.get_future().wait();
    std::thread clearer([&] { b->clear_reclaimer(); cleared = true; });
    for (int before = calls;; before = calls) {
        (void)b->take(1);
        if (calls == before) { break; } // this take found no reclaimer
        std::this_thread::yield();
    }
    const bool waited_for_run = !cleared.load(); resume.set_value(); taker.join(); clearer.join();
    require(waited_for_run && cleared, "clearing did not wait for a running reclaim");
}
static void result_errors_and_tracked_allocations() {
    files f;
    auto owner = std::make_shared<process_arbiter>(f.reader());
    auto a = checked(owner->make_client());
    require(a->take(1).code == ssd::status::invalid, "unconfigured core admission did not return invalid");
    checked(a->configure(config(true)));
    f.fail_usage = true;
    require(a->take(1).code == ssd::status::io, "missing bounded cgroup usage fell through to system-only admission");
    f.fail_usage = false;
    checked(a->begin_interval(0));
    auto tracked = a->take(GiB, 0, requester::outside, false, allocation_class::tracked);
    require(bool(tracked), "tracked ticket setup failed");
    f.available = 6*GiB; f.current = 2*GiB; tracked.value.commit();
    uint64_t unknown = 0;
    require(checked(a->end_interval(true, GiB, unknown)) && unknown == GiB && checked(a->state()).granted == 0,
        "cache held plus ticket grants hid real driver growth");
    auto crossing = a->take(256*MiB); require(bool(crossing), "crossing ticket setup failed");
    checked(a->begin_interval(0)); f.available -= 256*MiB; crossing.value.commit();
    require(!checked(a->end_interval(true, 0, unknown)) && unknown == 0 && checked(a->state()).overlap_skips == 1,
        "unmaterialized grant at interval start became driver growth");
    checked(a->begin_interval(0));
    // An external free can hide unknown driver growth if only the cumulative
    // grant counter is consulted; notify must invalidate the actor, not just peers.
    f.available += 128*MiB; checked(a->note_known_memory_change());
    require(!checked(a->end_interval(true, 0, unknown)) && unknown == 0 && checked(a->state()).overlap_skips == 2,
        "external free did not invalidate actor learning");
    checked(a->begin_interval(0)); f.available -= 2*GiB;
    require(checked(a->end_interval(true, 0, unknown)) && unknown == 2*GiB,
        "historical external grants masked later driver growth");
    auto zero = a->take(0); require(bool(zero) && bool(zero.value), "zero-byte successful result lost ticket status");
    zero.value.cancel();
    f.current = f.limit.load(); f.available = 0;
    actions reclaim; reclaim.reclaim_cache = [](uint64_t) -> bool { throw std::runtime_error("fixture callback"); };
    checked(a->set_reclaimer(reclaim));
    auto refused = a->take(1);
    require(!refused && refused.code == ssd::status::io && checked(a->state()).pending_bytes == 0,
        "callback exception escaped core or leaked pending");
    require(refused.error == "host callback: fixture callback", "a callback's error lost what it threw");
    auto broken = std::make_shared<process_arbiter>([](const std::string &, std::string &) -> bool { throw std::runtime_error("fixture reader"); });
    const auto unread = broken->make_client();
    require(unread.code == ssd::status::io && unread.error == "host owner initialization: fixture reader",
        "reader exception escaped owner construction or lost what it threw");
    auto exhausted = std::make_shared<process_arbiter>([](const std::string &, std::string &) -> bool { throw std::bad_alloc(); });
    require(exhausted->make_client().code == ssd::status::resource, "allocation failure escaped owner construction");
}
// On unified memory the cgroup does not charge the GPU tier's device memory. The envelope counts what the caches
// publish as held, so the RAM cache and the tier share it, and the system term (MemAvailable) does not count it
// twice. Off unified memory device memory is not this DRAM.
static void unified_device_held() {
    files f; f.limit = 8*GiB; f.current = GiB; f.available = 64*GiB;
    auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(), b = owner->make_client();
    a->configure(config(true)); b->configure(config(true));
    const auto before = b->measure(0);
    require(before.cgroup_surplus == 8*GiB - GiB - 512*MiB, "fixture envelope changed");
    checked(a->raw->set_device_held(5*GiB));
    require(a->state().device_held == 5*GiB && b->state().device_held == 0 && b->state().all_device_held == 5*GiB,
        "device memory was not published for the process");
    require(b->measure(0).cgroup_surplus == before.cgroup_surplus - 5*GiB &&
        b->measure(0).system_surplus == before.system_surplus,
        "the envelope did not count the tier's device memory, or MemAvailable counted it twice");
    // Neither the RAM cache nor the tier grows past the envelope the tier holds.
    require(!b->take(2*GiB, 0, requester::ram_cache, false, allocation_class::tracked),
        "the RAM cache grew into the envelope the GPU tier holds");
    require(!a->take(0, 2*GiB, requester::gpu_tier, false, allocation_class::tracked), "the GPU tier grew past the envelope");
    auto grows = a->take(0, GiB, requester::gpu_tier, false, allocation_class::tracked);
    require(bool(grows), "the GPU tier could not grow within the envelope");
    grows.cancel();
    // An allocation outside the caches that only the envelope refuses has the GPU tier give room first.
    std::vector<int> order;
    actions reclaim;
    reclaim.reclaim_tier = [&](uint64_t) { order.push_back(2); checked(a->raw->set_device_held(GiB)); return true; };
    reclaim.reclaim_cache = [&](uint64_t) { order.push_back(3); return false; };
    a->set_reclaimer(reclaim);
    auto outside = a->take(3*GiB);
    require(bool(outside) && order == std::vector<int>({2}), "the GPU tier did not give room in the envelope");
    outside.cancel(); a->clear_reclaimer();
    a->close();
    require(b->state().all_device_held == 0 && b->measure(0).cgroup_surplus == before.cgroup_surplus,
        "a closed context's device memory stayed in the envelope");
    files g; auto discrete = std::make_shared<test_owner>(g.reader()); auto d = discrete->make_client();
    d->configure(config(false));
    const auto plain = d->measure(0);
    checked(d->raw->set_device_held(5*GiB));
    require(d->state().device_held == 0 && d->measure(0).cgroup_surplus == plain.cgroup_surplus,
        "a discrete GPU's memory was counted in the host envelope");
}
// A machine of one cgroup scope under an unbounded root, whose files the scenarios below change between steps.
struct machine {
    std::string scope = "/sys/fs/cgroup/user.slice/run-1.scope";
    uint64_t limit = 8*GiB, current = 0, available = 0, file_pages = 0, refaults = 0;
    std::string zoneinfo; // empty: no /proc/zoneinfo, so no watermark boost
    process_arbiter::reader reader() {
        return [this](const std::string & path, std::string & text) {
            std::map<std::string, std::string> f;
            f["/proc/self/cgroup"] = "0::/user.slice/run-1.scope\n";
            f["/sys/fs/cgroup/user.slice/memory.max"] = "max\n";
            f[scope + "/memory.max"] = limit ? std::to_string(limit) + "\n" : "max\n";
            f[scope + "/memory.current"] = std::to_string(current) + "\n";
            f[scope + "/memory.stat"] = "anon 4096\nfile " + std::to_string(file_pages) + "\nactive_file 0\ninactive_file " +
                std::to_string(file_pages) + "\nworkingset_refault_file " + std::to_string(refaults) + "\n";
            f["/proc/meminfo"] = "MemTotal:       127000000 kB\nMemFree:          100000 kB\nMemAvailable:   " +
                std::to_string(available / 1024) + " kB\nActive(file):    1048576 kB\nInactive(file):  3145728 kB\n"
                "KReclaimable:     512000 kB\nHugePages_Total:       0\nHugepagesize:       2048 kB\n";
            if (!zoneinfo.empty()) { f["/proc/zoneinfo"] = zoneinfo; f["/proc/sys/vm/watermark_boost_factor"] = "15000\n"; }
            const auto it = f.find(path);
            if (it == f.end()) { return false; }
            text = it->second;
            return true;
        };
    }
};
// The zones of a DGX Spark (GB10, 4 KiB pages): their low watermarks reach the largest boost at DMA 613 and
// Normal 111957 pages. /proc/zoneinfo prints min, low and high with the boost added. MemAvailable keeps back
// (112570 + 20799) pages more at the full boost than with none, and the boosted min watermarks exceed unboosted
// high watermarks by (61 + 613 - 409) + (11230 + 111957 - 74638) = 48814 pages.
static std::string spark_zones(uint64_t dma_boost, uint64_t normal_boost) {
    auto zone = [&](const char * name, uint64_t boost, uint64_t min_w, uint64_t low, uint64_t high, uint64_t managed) {
        return std::string("Node 0, zone ") + name + "\n  pages free     1000\n        boost    " + std::to_string(boost) +
            "\n        min      " + std::to_string(min_w + boost) + "\n        low      " + std::to_string(low + boost) +
            "\n        high     " + std::to_string(high + boost) + "\n        spanned  524288\n        managed  " +
            std::to_string(managed) + "\n  pagesets\n    cpu: 0\n              count: 12\n              high:  999999\n              batch: 63\n";
    };
    return zone("DMA", dma_boost, 61, 235, 409, 174798) + zone("DMA32", 0, 0, 0, 0, 0) +
        zone("Normal", normal_boost, 11230, 42934, 74638, 31726918) + zone("Movable", 0, 32, 32, 32, 0);
}
// What a take outside the caches asks of the context's reclaimer, in order: on unified memory the deferred uploads,
// then the GPU tier for the allocation and the open prefill's pages, then the RAM cache; on a discrete GPU the RAM
// cache alone. A take at the full watermark boost makes room for the boost too.
static void reclaim_order() {
    machine m;
    std::vector<std::string> calls;
    uint64_t tier_bytes = 0;
    bool tier_live = false;
    actions reclaim;
    reclaim.collect_deferred = [&] { calls.push_back("collect"); };
    reclaim.reclaim_tier = [&](uint64_t bytes) {
        calls.push_back("tier"); tier_bytes = bytes;
        if (tier_live) { return false; }
        m.available += 512*MiB; // one block of the tier, outside the cgroup
        return true;
    };
    reclaim.reclaim_cache = [&](uint64_t) {
        calls.push_back("cache");
        if (!m.current) { return false; }
        m.current -= 512*MiB; m.available += 512*MiB; // RAM cache slots are cgroup memory
        return true;
    };
    auto client = [&](bool unified) {
        auto owner = std::make_shared<test_owner>(m.reader());
        auto c = owner->make_client();
        auto conf = config(unified); conf.reclaimable_file = false;
        c->configure(conf); c->set_reclaimer(reclaim);
        return std::make_pair(owner, std::move(c));
    };
    // A discrete GPU: the cgroup term binds; the tier is never asked, the RAM cache gives back.
    m.available = 100*GiB; m.current = 7*GiB + 768*MiB;
    {
        auto [owner, d] = client(false);
        const auto r = d->measure(256*MiB);
        require(r.cgroup == room_pressure && r.cgroup_shortage == 512*MiB && r.system && !r.system_shortage,
            "discrete: the cgroup term did not bind");
        auto t = d->take(256*MiB);
        require(bool(t) && calls == std::vector<std::string>{ "cache" }, "discrete: a take did not reclaim only the RAM cache");
        require(checked(d->raw->dram_bytes(1*MiB, 2*MiB)) == 1*MiB, "discrete: device memory counted against the DRAM");
    }
    // Unified memory: the GPU tier is invisible to the cgroup, so the system term binds; the take collects the
    // deferred uploads, then asks the tier for room for the allocation, and the RAM cache keeps its slots.
    calls.clear();
    m.limit = 100*GiB; m.current = 1*GiB; m.file_pages = 300*MiB; m.refaults = 10; m.available = 2*GiB + 256*MiB;
    const uint64_t checkpoint = 1930*MiB;
    {
        auto [owner, u] = client(true);
        require(u->update_file_reserve() && u->state().floor == 812*MiB, "unified: the file reserve was not measured");
        require(checked(u->raw->dram_bytes(1*MiB, 2*MiB)) == 3*MiB, "unified: device memory not counted against the DRAM");
        const auto r = u->measure(checkpoint);
        require(r.cgroup == room_ok && r.system_shortage == 812*MiB + checkpoint - m.available, "unified: the system term did not bind");
        auto t = u->take(checkpoint);
        require(bool(t) && calls == std::vector<std::string>({ "collect", "tier" }) && tier_bytes == checkpoint &&
            u->state().granted == checkpoint, "unified: a take did not drain deferred uploads and then reclaim the tier");
        t.cancel();
        // A live layer: the tier refuses without blocking and the RAM cache cannot cover the rest. The run needs the
        // allocation and the cgroup holds it, so it still goes ahead below the floor.
        calls.clear(); tier_live = true; m.available = 2*GiB; m.current = 0;
        auto below = u->take(checkpoint);
        require(bool(below) && calls == std::vector<std::string>({ "collect", "tier", "cache" }),
            "unified: a take below the floor did not ask every cache or was refused within the limit");
        below.cancel();
        tier_live = false;
    }
    // An open prefill's pages: the tier keeps them free beside the allocation.
    calls.clear();
    m.limit = 100*GiB; m.current = 1*GiB; m.file_pages = 0; m.available = 1*GiB;
    {
        auto [owner, u] = client(true);
        u->set_prefill_pages(1*GiB);
        auto t = u->take(256*MiB);
        require(calls.size() >= 2 && calls[1] == "tier" && tier_bytes == 256*MiB + 1*GiB,
            "prefill pages: the tier was not asked to keep them free beside the allocation");
    }
    // At the full watermark boost: room for what the boost can still withdraw from MemAvailable and for the boosted
    // min-watermark excess above unboosted high watermarks.
    calls.clear();
    m.zoneinfo = spark_zones(0, 0); m.limit = 100*GiB; m.current = 1*GiB; m.file_pages = 300*MiB; m.refaults = 10;
    {
        auto [owner, u] = client(true);
        require(u->update_file_reserve(), "boost: the file reserve was not measured");
        const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
        const uint64_t excess = ((61 + 613 - 409) + (11230 + 111957 - 74638)) * page;
        const uint64_t full = (112570 + 20799) * page + excess;
        m.available = 812*MiB + checkpoint + full - 256*MiB; // fits MemAvailable as it is, not at the full boost
        const auto plain = u->measure(checkpoint), boosted = u->measure(checkpoint, true);
        require(plain.fits() && plain.boost_headroom == 0 && !boosted.fits() && boosted.boost_headroom == full &&
            boosted.system_shortage == 256*MiB, "boost: the two readings of MemAvailable");
        auto t = u->take(checkpoint);
        require(bool(t) && calls == std::vector<std::string>({ "collect", "tier" }) && m.available >= 812*MiB + checkpoint + full,
            "boost: a take did not make room for the boost");
    }
}
// An allocation outside the caches is one the run needs. Once the caches have given back what they hold, it goes
// ahead below the floor and the reserve, with MemAvailable short, and with no finite limit at all: only a limit it
// would not fit refuses it. The caches' own growth stays within both terms.
static void needed_allocations() {
    machine m; m.limit = 8*GiB; m.current = 6*GiB; m.available = 256*MiB; // the system term is short of its floor
    auto owner = std::make_shared<test_owner>(m.reader());
    auto c = owner->make_client(); c->configure(config(false));
    const auto r = c->measure(GiB);
    require(!r.fits() && r.limits == room_ok && !r.limits_shortage && r.within_limits(GiB),
        "needed: the limits did not hold what the terms refuse");
    auto needed = c->take(GiB);
    require(bool(needed), "needed: an allocation the run needs was held to the floor");
    needed.cancel();
    require(!c->take(GiB, 0, requester::ram_cache, false, allocation_class::tracked),
        "needed: the RAM cache grew below the floor");
    // A prompt pass's memory, reserved with its graph, is the run's too: the machine's memory short of its floor does
    // not refuse it. Within this process's own limit it keeps the reserve beside it, so it is refused where the
    // limit holds it but not the reserve too, where an allocation the run needs still goes ahead (a smaller pass
    // follows).
    auto pass = c->take(GiB, 0, requester::pass, false, allocation_class::tracked);
    require(bool(pass), "needed: a prompt pass's memory was refused for the machine's memory alone");
    pass.cancel();
    m.current = 6*GiB + 768*MiB; // the limit holds 1 GiB more, not the reserve beside it
    require(!c->take(GiB, 0, requester::pass, false, allocation_class::tracked),
        "needed: a prompt pass's memory took this process's reserve");
    auto within = c->take(GiB);
    require(bool(within), "needed: an allocation the run needs was held to the reserve");
    within.cancel();
    m.current = 6*GiB;
    // Past the limit itself it is refused, and the error says which rule did.
    auto past = c->raw->take(2*GiB + 1);
    require(!past && past.code == ssd::status::resource && past.error == "host memory limit refused" &&
        past.value.observation().limits_shortage == 1, "needed: an allocation past the limit was admitted or misreported");
    // Reclaimable file pages are room under the limit, as in the envelope.
    m.file_pages = GiB;
    auto files_room = c->take(2*GiB + 512*MiB);
    require(bool(files_room), "needed: the limit counted reclaimable file pages as use");
    files_room.cancel();
    // No finite limit and no memory available: nothing refuses it.
    m.limit = 0; m.available = 0; m.file_pages = 0;
    auto unbounded = c->take(4*GiB);
    require(bool(unbounded) && c->measure(4*GiB).limits == room_ok,
        "needed: an allocation the run needs was refused without a finite limit");
}
// A prompt pass's memory while another process takes memory: the RAM cache gives back what the machine lacks, and
// the other process takes more meanwhile, so the machine is still short after it. The pass goes ahead all the same:
// the memory available on the machine, which other processes change, only decides what the cache gives back first.
// The RAM cache's own growth stays within both terms.
static void pass_while_others_take_memory() {
    machine m; m.limit = 100*GiB; m.current = 20*GiB;
    auto owner = std::make_shared<test_owner>(m.reader());
    auto c = owner->make_client();
    auto conf = config(false); conf.reclaimable_file = false;
    c->configure(conf);
    int gave = 0;
    actions reclaim;
    reclaim.reclaim_cache = [&](uint64_t) {
        ++gave;
        m.current -= 64*MiB; m.available += 64*MiB; // the cache's slots
        m.available -= 96*MiB;                       // another process, at the same time
        return true;
    };
    c->set_reclaimer(reclaim);
    const uint64_t workspace = 57*MiB, short_by = 16*MiB;
    m.available = c->state().floor + workspace - short_by;
    auto pass = c->take(workspace, 0, requester::pass, false, allocation_class::tracked);
    require(bool(pass) && gave == 1, "others: a prompt pass's memory was refused over memory another process took");
    pass.cancel();
    m.available = c->state().floor + workspace - short_by;
    require(!c->take(workspace, 0, requester::ram_cache, false, allocation_class::tracked),
        "others: the RAM cache grew while the machine was short of its floor");
}
// The margin learns untracked growth within a decode token on unified memory and never shrinks. An interval begins
// after a boundary resized the caches and ends at the next boundary before it resizes anything.
static void margin_learning() {
    machine m; m.limit = 100*GiB; m.available = 50*GiB;
    auto owner = std::make_shared<test_owner>(m.reader());
    auto u = owner->make_client(); u->configure(config(true));
    uint64_t untracked = 0;
    require(!u->end_interval(true, 10*GiB, untracked) && untracked == 0, "an interval ended that never began");
    u->begin_interval(10*GiB);
    m.available -= 1*GiB; // the tier grew a block: tracked
    require(!u->end_interval(true, 11*GiB, untracked) && untracked == 0, "tracked growth counted as untracked");
    u->begin_interval(11*GiB);
    m.available -= 300*MiB; // untracked, below the margin
    require(!u->end_interval(true, 11*GiB, untracked) && untracked == 300*MiB && u->state().margin == 512*MiB,
        "growth below the margin raised it");
    u->begin_interval(11*GiB);
    m.available -= 900*MiB; // untracked, beyond the margin: the margin becomes it
    require(u->end_interval(true, 11*GiB, untracked) && untracked == 900*MiB && u->state().margin == 900*MiB &&
        u->state().floor == 900*MiB && u->state().reserve == 512*MiB, "untracked growth did not raise the margin alone");
    // The boundary gives 3 GiB of tier blocks back and MemAvailable lags the free: outside every interval.
    u->begin_interval(8*GiB);
    m.available += 3*GiB;
    require(!u->end_interval(true, 8*GiB, untracked) && untracked == 0, "a boundary shrink counted as untracked");
    u->begin_interval(8*GiB);
    m.available -= 600*MiB;
    require(!u->end_interval(true, 8*GiB, untracked) && u->state().margin == 900*MiB, "the margin shrank or moved");
    u->begin_interval(8*GiB);
    auto checkpoint = u->take(2*GiB); m.available -= 2*GiB; checkpoint.commit(); // an allocation the arbiter admitted
    require(!u->end_interval(true, 8*GiB, untracked) && untracked == 0, "a grant counted as untracked");
    u->begin_interval(8*GiB);
    m.available -= 5*GiB; // a prefill came between: nothing is learned
    require(!u->end_interval(false, 8*GiB, untracked) && u->state().margin == 900*MiB, "a non-consecutive boundary learned");
    // The boost the kernel raises within a decode token is not untracked growth: MemAvailable falls by what the
    // headroom shrinks.
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    m.zoneinfo = spark_zones(0, 0); m.available = 50*GiB;
    u->begin_interval(10*GiB);
    m.zoneinfo = spark_zones(0, 111957); m.available -= (111957 + 20799) * page; // the reclaimable half's share as well
    require(!u->end_interval(true, 10*GiB, untracked) && untracked == 0, "boost: a raised boost counted as growth");
    u->begin_interval(10*GiB);
    m.zoneinfo = spark_zones(0, 0); m.available += (111957 + 20799) * page; m.available -= 1*GiB; // kswapd dropped it
    require(u->end_interval(true, 10*GiB, untracked) && untracked == 1*GiB && u->state().margin == 1*GiB,
        "boost: growth behind a dropped boost");
    // A discrete GPU learns nothing.
    machine dm; dm.limit = 100*GiB; dm.available = 50*GiB;
    auto discrete_owner = std::make_shared<test_owner>(dm.reader());
    auto d = discrete_owner->make_client(); d->configure(config(false));
    d->begin_interval(0);
    dm.available -= 5*GiB;
    require(!d->end_interval(true, 0, untracked) && d->state().margin == 512*MiB, "a discrete GPU learned a margin");
}
// A take of nothing is admitted whatever the room, so it reads no file; a take of something measures the room.
static void zero_takes_measure_nothing() {
    files f; auto owner = std::make_shared<test_owner>(f.reader()); auto a = owner->make_client(); a->configure(config());
    const uint64_t before = f.reads;
    { auto t = a->take(0); require(bool(t), "a take of nothing was refused"); t.commit(); }
    { auto t = a->take(0, 0, requester::ram_cache, true, allocation_class::tracked); require(bool(t), "a cache's take of nothing was refused"); t.commit(); }
    { auto t = a->take(0, 256*MiB, requester::gpu_tier, false, allocation_class::tracked); require(bool(t), "a discrete GPU's take was refused"); t.commit(); }
    require(f.reads == before, "a take of nothing measured the room");
    f.readable = false;
    { auto t = a->take(0, 0, requester::ram_cache, true, allocation_class::tracked); require(bool(t), "an unreadable room refused a take of nothing"); }
    f.readable = true;
    { auto t = a->take(MiB); require(bool(t), "a take of one MiB was refused"); }
    require(f.reads > before, "a take of something did not measure the room");
}

// The GPUs the ledger reads the video memory of (gpu_set): those every open context named, by PCI address; all of them
// once one named has no address. On Windows a GPU no context named is never queried: on a laptop the idle discrete GPU
// took 0.1 to 1 s a query, and the ledger queried it every measurement.
static void gpus_in_use() {
    gpu_set set;
    require(set.empty() && !set.has(0x010000), "an empty set names no GPU");
    set.add_pci("0000:01:00.0"); set.add_pci("0000:01:00.0"); set.add_pci("0000:c3:1f.7");
    require(set.count == 2 && set.has(0x010000) && set.has(0xc31f07) && !set.has(0x020000), "PCI bus ids by address");
    const char * unreadable[] = { nullptr, "", "01:00.0", "0000:100:00.0", "0000:01:20.0", "0000:01:00.8" };
    for (const char * bad : unreadable) {
        gpu_set one; one.add_pci(bad);
        require(one.every && one.has(0x020000), "a GPU without a readable address makes every GPU count");
    }
    gpu_set many;
    for (uint32_t i = 0; i < 17; ++i) { many.add(i << 16); }
    require(many.every, "more GPUs than the set holds make every GPU count");
    require(gpu_set::all().every && !gpu_set::all().empty(), "all() names every GPU");

    files f; auto owner = std::make_shared<test_owner>(f.reader());
    auto a = owner->make_client(), b = owner->make_client();
    a->use_gpu("0000:01:00.0"); // before configure, as a context names its GPUs while it attaches its backends
    a->configure(config()); b->configure(config());
    b->use_gpu("0000:02:00.0");
    auto seen = b->state().gpus;
    require(seen.count == 2 && seen.has(0x010000) && seen.has(0x020000) && !seen.every, "every context's GPUs");
    a->close();
    seen = b->state().gpus;
    require(seen.count == 1 && seen.has(0x020000) && !seen.has(0x010000), "a closed context's GPUs leave the set");
    b->use_gpu(nullptr);
    require(b->state().gpus.every, "a GPU without an id makes every GPU count");
}

// The RAM cache's load step on unified memory (expert-cache.h reserve_at_load): one take admits all of its slots, and
// it measures MemAvailable at the full watermark boost, so the slots are sized from that room. Sized from MemAvailable
// as it is, the step also asked for the boost's headroom and was refused whole, and the cache started empty, every
// expert read from the drive first: a DGX Spark (GB10) whenever its zones were not boosted at load.
static void cache_load_at_full_boost() {
    machine m; m.zoneinfo = spark_zones(0, 0); m.limit = 100*GiB; m.current = 1*GiB; m.available = 64*GiB;
    auto owner = std::make_shared<process_arbiter>(m.reader());
    auto client = checked(owner->make_client());
    expert_cache_options options;
    options.host = client.get(); options.budget = config(true);
    options.cache_policy = "lru"; options.cache_allocation = "uniform"; options.cache_keep = true;
    options.cache_partial_reclaim = true;
    expert_cache cache(options); // configures the client
    const room plain = checked(client->measure(0)), boosted = checked(client->measure(0, true));
    require(plain.boost_headroom == 0 && boosted.boost_headroom > 256*MiB, "load step: the zones' boost headroom");
    // 32 MiB of room at the full boost; MemAvailable as it is also holds the headroom
    m.available = plain.floor + boosted.boost_headroom + 32*MiB;
    const int32_t layers[2] = { 1, 2 };
    const uint64_t read[3] = { 64*1024, 64*1024, 64*1024 };
    cache.configure(expert_cache::auto_budget, layers, 2, 256, read, 256);
    double us = 0;
    const size_t loaded = cache.reserve_at_load(8, 1, us);
    require(loaded > 0 && cache.stats.committed_bytes == loaded * cache.stride,
        "load step: the take at the full boost refused the slots");
    require(loaded * cache.stride <= 32*MiB, "load step: the slots took the boost's headroom");
}

// Discrete Linux host with MemoryMax == MemTotal, empty page cache, non-zero CmaFree, and watermark_boost_factor=15000:
// MemAvailable stays inflated by CmaFree plus the boosted min-watermark excess above unboosted WMARK_HIGH right up to
// global OOM. The RAM cache must leave both reserves and its floor free at load and during decode growth.
static void discrete_cma_and_boost_oom_guard() {
    const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    uint64_t available = 2*GiB, cma_free = 472*MiB, normal_boost = 0;
    auto reader = [&](const std::string & path, std::string & text) -> bool {
        if (path == "/proc/self/cgroup") { text = "0::/system.slice/run-1.scope\n"; return true; }
        if (path == "/sys/fs/cgroup/system.slice/memory.max") { text = "max\n"; return true; }
        if (path == "/sys/fs/cgroup/system.slice/run-1.scope/memory.max") { text = std::to_string(126*GiB) + "\n"; return true; }
        if (path == "/sys/fs/cgroup/system.slice/run-1.scope/memory.current") { text = std::to_string(120*GiB) + "\n"; return true; }
        if (path == "/sys/fs/cgroup/system.slice/run-1.scope/memory.stat") {
            text = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
            return true;
        }
        if (path == "/proc/meminfo") {
            text = "MemTotal:       131747816 kB\nMemFree:        1495012 kB\nMemAvailable:   " +
                std::to_string(available / 1024) + " kB\nActive(file):          0 kB\nInactive(file):        0 kB\n"
                "KReclaimable:      47884 kB\nCmaTotal:         524288 kB\nCmaFree:          " +
                std::to_string(cma_free / 1024) + " kB\nHugePages_Total:       0\nHugepagesize:       2048 kB\n";
            return true;
        }
        if (path == "/proc/zoneinfo") {
            auto z = [&](const char * name, uint64_t boost, uint64_t min_w, uint64_t low, uint64_t high, uint64_t managed) {
                return std::string("Node 0, zone ") + name + "\n  pages free     1000\n        boost    " +
                    std::to_string(boost) + "\n        min      " + std::to_string(min_w + boost) +
                    "\n        low      " + std::to_string(low + boost) + "\n        high     " +
                    std::to_string(high + boost) + "\n        spanned  524288\n        managed  " +
                    std::to_string(managed) + "\n";
            };
            text = z("DMA", 0, 2, 5, 8, 3840) + z("DMA32", 0, 317, 892, 1467, 667301) +
                z("Normal", normal_boost, 16576, 46581, 76586, 32265813);
            return true;
        }
        if (path == "/proc/sys/vm/watermark_boost_factor") { text = "15000\n"; return true; }
        return false;
    };
    auto owner = std::make_shared<process_arbiter>(reader);
    auto client = checked(owner->make_client());
    checked(client->configure(config(false)));
    const uint64_t expected_excess = ((2 + 512 - 8) + (317 + 2200 - 1467) + (16576 + 114879 - 76586)) * page;
    const room plain = checked(client->measure(0, false));
    require(plain.system && plain.available == available - cma_free && plain.boost_headroom == 0,
        "discrete OOM guard: plain measure did not deduct CmaFree");
    const room full_unboosted = checked(client->measure(0, true));
    require(full_unboosted.system && full_unboosted.boost_headroom == expected_excess &&
        full_unboosted.available == available - cma_free - expected_excess,
        "discrete OOM guard: full-boost measure missed min_watermark_excess with empty page cache");
    // Even after Normal reaches its peak boost (114879 pages), excess stays identical.
    normal_boost = 114879;
    const room full_boosted = checked(client->measure(0, true));
    require(full_boosted.boost_headroom == expected_excess && full_boosted.available == full_unboosted.available,
        "discrete OOM guard: min_watermark_excess changed across boost transitions");
    // At the real OOM boundary (MemAvailable = 673 MiB < CmaFree + excess + floor), RAM cache admission is refused.
    available = 673*MiB;
    require(!client->take(14*MiB, 0, requester::ram_cache, false, allocation_class::tracked),
        "discrete OOM guard: RAM cache grew into CmaFree + boosted min watermark");
    // With 32 MiB above CmaFree + excess + floor, load step fits only within that 32 MiB.
    normal_boost = 0;
    available = 512*MiB + cma_free + expected_excess + 32*MiB;
    expert_cache_options options;
    options.host = client.get(); options.budget = config(false);
    options.cache_policy = "lru"; options.cache_allocation = "uniform"; options.cache_keep = true;
    options.cache_partial_reclaim = true;
    expert_cache cache(options);
    const int32_t layers[2] = { 1, 2 };
    const uint64_t read[3] = { 64*1024, 64*1024, 64*1024 };
    cache.configure(expert_cache::auto_budget, layers, 2, 256, read, 256);
    double us = 0;
    const size_t loaded = cache.reserve_at_load(8, 1, us);
    require(loaded > 0 && cache.stats.committed_bytes <= 32*MiB,
        "discrete OOM guard: load step exceeded usable non-CMA, above-boosted-min room");
}

static void homes_device_held_and_reclaimer() {
    machine m; m.limit = 16*GiB; m.current = 4*GiB; m.available = 8*GiB;
    auto owner = std::make_shared<test_owner>(m.reader());
    auto c = owner->make_client();
    c->configure(config(true));

    // homes_device_held sums independently with tier device_held on unified memory.
    checked(c->raw->set_device_held(2*GiB));
    checked(c->raw->set_homes_device_held(3*GiB));
    require(c->state().device_held == 5*GiB && c->state().all_device_held == 5*GiB,
        "homes: device_held did not sum tier + homes");
    checked(c->raw->set_device_held(0));
    require(c->state().device_held == 3*GiB, "homes: clearing tier clobbered homes_device_held");

    // Homes reclaimer runs on unified outside/pass even when no executor set_reclaimer() is registered.
    std::vector<int> order;
    uint64_t asked_bytes = 0;
    checked(c->raw->set_homes_reclaimer([&](uint64_t bytes) {
        order.push_back(4);
        asked_bytes = bytes;
        checked(c->raw->set_homes_device_held(0));
        checked(c->raw->note_known_memory_change());
        m.available += 3*GiB;
        return true;
    }));
    must_throw([&] { checked(c->raw->set_homes_reclaimer([](uint64_t) { return false; })); },
        "homes: duplicate homes reclaimer was accepted");

    // ram_cache must NOT trigger homes_reclaimer.
    m.available = 2*GiB;
    require(!c->take(2*GiB, 0, requester::ram_cache, false, allocation_class::tracked),
        "homes: ram_cache unexpectedly admitted");
    require(order.empty(), "homes: ram_cache triggered homes_reclaimer");

    // outside triggers homes_reclaimer directly (even with no executor reclaimer!).
    auto t = c->take(2*GiB, 0, requester::outside);
    require(bool(t) && order == std::vector<int>({4}) && asked_bytes >= 2*GiB,
        "homes: outside admission did not invoke standalone homes_reclaimer");
    t.cancel();

    // When executor reclaimer IS registered, order is tier (2) -> cache (3) -> homes (4).
    order.clear();
    checked(c->raw->set_homes_device_held(3*GiB));
    m.available = 1*GiB;
    actions reclaim;
    reclaim.reclaim_tier = [&](uint64_t) { order.push_back(2); return true; };
    reclaim.reclaim_cache = [&](uint64_t) { order.push_back(3); return true; };
    c->set_reclaimer(reclaim);
    auto pass = c->take(2*GiB, 0, requester::pass, false, allocation_class::tracked);
    require(bool(pass) && order == std::vector<int>({2, 3, 4}),
        "homes: reclaim order with executor was not tier -> cache -> homes");
    pass.cancel();

    // requester::homes reclaims tier -> cache only (never homes_reclaimer) and enforces both terms.
    order.clear();
    checked(c->raw->set_homes_device_held(3*GiB));
    m.available = 1*GiB;
    actions reclaim_for_homes;
    reclaim_for_homes.reclaim_tier = [&](uint64_t) { order.push_back(2); m.available += 1*GiB; return true; };
    reclaim_for_homes.reclaim_cache = [&](uint64_t) { order.push_back(3); m.available += 2*GiB; return true; };
    c->raw->clear_reclaimer();
    c->set_reclaimer(reclaim_for_homes);
    auto hp = c->take(0, 2*GiB, requester::homes, false, allocation_class::tracked);
    require(bool(hp) && order == std::vector<int>({2, 3}),
        "homes: requester::homes did not reclaim tier -> cache without invoking homes_reclaimer");
    hp.cancel();

    // Refittable oversized prompt pass: when homes_reclaimer declines to evict homed layers,
    // an oversized requester::pass exceeding the cgroup envelope fails cleanly with homes intact,
    // allowing a refitted smaller pass to succeed without evicting homed layers.
    {
        order.clear();
        c->raw->clear_homes_reclaimer();
        c->raw->clear_reclaimer();
        m.limit = 10*GiB; m.current = 4*GiB; m.available = 6*GiB;
        checked(c->raw->set_homes_device_held(3*GiB));
        bool protect_homes = true;
        checked(c->raw->set_homes_reclaimer([&](uint64_t) {
            order.push_back(4);
            if (protect_homes) {
                return false;
            }
            checked(c->raw->set_homes_device_held(0));
            checked(c->raw->note_known_memory_change());
            m.available += 3*GiB;
            return true;
        }));
        // Oversized 4 GiB prompt compute growth exceeds remaining envelope (10 - 4 - 3 - 0.5 = 2.5 GiB):
        // homes_reclaimer declines while protect_homes is active -> refused cleanly with 3 GiB homes intact!
        auto big = c->take(0, 4*GiB, requester::pass, false, allocation_class::tracked);
        require(!big && order == std::vector<int>({4}) && c->state().device_held == 3*GiB,
            "homes: protected oversized pass evicted homed layers or was unexpectedly admitted");
        // Refitted 1 GiB prompt compute growth fits with all 3 GiB homed layers still intact.
        order.clear();
        auto small = c->take(0, 1*GiB, requester::pass, false, allocation_class::tracked);
        require(bool(small) && order.empty() && c->state().device_held == 3*GiB,
            "homes: refitted smaller pass did not succeed with intact homes");
        small.cancel();
        // Once protection lifts (ubatch <= 512 floor or KV growth), homes_reclaimer evicts and admits.
        protect_homes = false;
        auto floor_pass = c->take(0, 4*GiB, requester::pass, false, allocation_class::tracked);
        require(bool(floor_pass) && order == std::vector<int>({4}) && c->state().device_held == 0,
            "homes: unprotected pass did not reclaim homes to fit");
        floor_pass.cancel();
        m.limit = 16*GiB; m.current = 4*GiB; m.available = 8*GiB;
    }

    // Clearing homes reclaimer prevents further calls.
    order.clear();
    c->raw->clear_homes_reclaimer();
    c->raw->clear_reclaimer();
    m.available = 1*GiB;
    auto t2 = c->take(2*GiB, 0, requester::outside);
    require(bool(t2) && order.empty(), "homes: cleared homes_reclaimer still ran");
    t2.cancel();

    // Discrete context ignores set_homes_device_held and does not invoke homes_reclaimer.
    machine dm; dm.limit = 16*GiB; dm.current = 4*GiB; dm.available = 1*GiB;
    auto discrete_owner = std::make_shared<test_owner>(dm.reader());
    auto d = discrete_owner->make_client();
    d->configure(config(false));
    checked(d->raw->set_homes_device_held(4*GiB));
    require(d->state().device_held == 0, "homes: discrete context counted homes_device_held");
    bool discrete_called = false;
    checked(d->raw->set_homes_reclaimer([&](uint64_t) { discrete_called = true; return true; }));
    auto dt = d->take(2*GiB, 0, requester::outside);
    require(bool(dt) && !discrete_called, "homes: discrete context invoked homes_reclaimer");
    dt.cancel();
}

static void envelope_surplus_terms() {
    // Direct truth-table checks on room::envelope_surplus():
    {
        // Finite envelope has ample room, but transient system pressure pushes surplus() to 0.
        room r;
        r.cgroup = room_ok; r.cgroup_surplus = 10 * GiB; r.limits = room_ok;
        r.system = true; r.available = 200 * MiB; r.floor = 512 * MiB;
        r.system_shortage = 312 * MiB; r.system_surplus = 0;
        require(r.surplus() == 0, "envelope_surplus: expected surplus() == 0 under system shortage");
        require(r.envelope_surplus() == 10 * GiB, "envelope_surplus: must keep finite cgroup_surplus under system pressure");
    }
    {
        // Finite envelope exhausted (e.g. tight host.budget_mib or cgroup memory.max): must return 0 even with ample system RAM.
        room r;
        r.cgroup = room_pressure; r.cgroup_shortage = 128 * MiB; r.cgroup_surplus = 0; r.limits = room_pressure;
        r.system = true; r.available = 32 * GiB; r.floor = 512 * MiB; r.system_surplus = 31 * GiB;
        require(r.surplus() == 0, "envelope_surplus: expected surplus() == 0 under cgroup pressure");
        require(r.envelope_surplus() == 0, "envelope_surplus: must respect exhausted finite envelope");
    }
    {
        // Unbounded host (no finite cgroup memory.max): falls back to available memory when available < floor.
        room r;
        r.cgroup = room_unreadable; r.limits = room_ok;
        r.system = true; r.available = 400 * MiB; r.floor = 512 * MiB;
        r.system_shortage = 112 * MiB; r.system_surplus = 0;
        require(r.surplus() == 0, "envelope_surplus: expected surplus() == 0 on unbounded host below floor");
        require(r.envelope_surplus() == 400 * MiB, "envelope_surplus: unbounded host must fall back to available memory");
    }
    {
        // Unreadable envelope and limits: falls back conservatively to surplus().
        room r;
        r.cgroup = room_unreadable; r.limits = room_unreadable;
        r.system = true; r.available = 400 * MiB; r.floor = 512 * MiB;
        r.system_shortage = 112 * MiB; r.system_surplus = 0;
        require(r.envelope_surplus() == 0, "envelope_surplus: unreadable limits must fall back to surplus()");
    }

    // End-to-end process_arbiter measurement with injected cgroup + low MemAvailable.
    files f;
    f.limit = 16 * GiB;
    f.current = 5 * GiB;
    f.available = 256 * MiB; // below 512 MiB floor -> system_shortage > 0 -> surplus() == 0
    auto owner = std::make_shared<test_owner>(f.reader());
    auto c = owner->make_client();
    c->configure(config(true));
    const room under_sys_pressure = c->measure(0);
    require(under_sys_pressure.surplus() == 0, "arbiter envelope_surplus: expected 0 surplus under system pressure");
    require(under_sys_pressure.envelope_surplus() == 16 * GiB - 5 * GiB - 512 * MiB,
        "arbiter envelope_surplus: expected full finite envelope minus reserve");

    // Exhausting memory.max drops envelope_surplus() to 0 even when MemAvailable is abundant.
    f.limit = 5 * GiB;
    f.current = 5 * GiB;
    f.available = 32 * GiB;
    const room under_env_pressure = c->measure(0);
    require(under_env_pressure.surplus() == 0 && under_env_pressure.envelope_surplus() == 0,
        "arbiter envelope_surplus: exhausted cgroup limit must return 0");
}

static void page_cache_reclaimer_step0_and_lifecycle() {
    // 1. Unified host: Step 0 fires FIRST before tier, cache, and homes for ALL requesters
    //    (outside, pass, ram_cache, gpu_tier, homes).
    {
        machine m; m.limit = 16 * GiB; m.current = 4 * GiB; m.available = 1 * GiB;
        auto owner = std::make_shared<test_owner>(m.reader());
        auto c = owner->make_client();
        c->configure(config(true));

        // page_cache_held does NOT reduce fits() or surplus().
        const auto baseline = c->measure(0);
        checked(c->raw->set_page_cache_held(6 * GiB));
        require(c->state().page_cache_held == 6 * GiB, "page_cache: state did not publish page_cache_held");
        equal_room(c->measure(0), baseline);

        std::vector<int> order;
        bool step0_resolves = false;
        checked(c->raw->set_page_cache_reclaimer([&](uint64_t) {
            order.push_back(0);
            checked(c->raw->set_page_cache_held(0));
            if (step0_resolves) {
                m.available = 10 * GiB;
            }
            return true;
        }));
        must_throw([&] { checked(c->raw->set_page_cache_reclaimer([](uint64_t) { return false; })); },
            "page_cache: duplicate page-cache reclaimer accepted");

        actions reclaim;
        reclaim.reclaim_tier = [&](uint64_t) { order.push_back(2); return true; };
        reclaim.reclaim_cache = [&](uint64_t) { order.push_back(3); return true; };
        c->set_reclaimer(reclaim);
        checked(c->raw->set_homes_reclaimer([&](uint64_t) { order.push_back(4); return true; }));

        // When Step 0 resolves the shortage, tier/cache/homes are NEVER touched (for all requesters).
        step0_resolves = true;
        for (const requester who : {requester::outside, requester::pass, requester::ram_cache,
                                    requester::gpu_tier, requester::homes}) {
            order.clear();
            m.available = 1 * GiB;
            checked(c->raw->set_page_cache_held(6 * GiB));
            const uint64_t h = (who == requester::gpu_tier || who == requester::homes) ? 0 : 2 * GiB;
            const uint64_t d = (who == requester::gpu_tier || who == requester::homes) ? 2 * GiB : 0;
            auto t = c->take(h, d, who, false, allocation_class::tracked);
            require(bool(t) && order == std::vector<int>({0}),
                "page_cache: Step 0 did not resolve shortage without touching higher tiers");
            t.cancel();
        }

        // When Step 0 does NOT resolve the shortage, fallback order preserves exact priority.
        step0_resolves = false;
        {
            order.clear(); m.available = 1 * GiB; checked(c->raw->set_page_cache_held(2 * GiB));
            auto t = c->take(2 * GiB, 0, requester::outside);
            require(bool(t) && order == std::vector<int>({0, 2, 3, 4}),
                "page_cache: outside order was not page_cache -> tier -> cache -> homes");
            t.cancel();
        }
        {
            order.clear(); m.available = 1 * GiB; checked(c->raw->set_page_cache_held(2 * GiB));
            auto t = c->take(2 * GiB, 0, requester::pass, false, allocation_class::tracked);
            require(bool(t) && order == std::vector<int>({0, 2, 3, 4}),
                "page_cache: pass order was not page_cache -> tier -> cache -> homes");
            t.cancel();
        }
        {
            order.clear(); m.available = 1 * GiB; checked(c->raw->set_page_cache_held(2 * GiB));
            auto t = c->take(2 * GiB, 0, requester::ram_cache, false, allocation_class::tracked);
            require(!t && order == std::vector<int>({0, 3}),
                "page_cache: ram_cache order was not page_cache -> cache");
        }
        {
            order.clear(); m.available = 1 * GiB; checked(c->raw->set_page_cache_held(2 * GiB));
            auto t = c->take(0, 2 * GiB, requester::gpu_tier, false, allocation_class::tracked);
            require(!t && order == std::vector<int>({0}),
                "page_cache: gpu_tier did not run Step 0 only without touching tier/cache/homes");
        }
        {
            order.clear(); m.available = 1 * GiB; checked(c->raw->set_page_cache_held(2 * GiB));
            auto t = c->take(0, 2 * GiB, requester::homes, false, allocation_class::tracked);
            require(!t && order == std::vector<int>({0, 2, 3}),
                "page_cache: homes order was not page_cache -> tier -> cache");
        }
    }

    // 2. Discrete host: set_page_cache_held and Step 0 both work on discrete hosts too!
    {
        machine dm; dm.limit = 16 * GiB; dm.current = 4 * GiB; dm.available = 1 * GiB;
        auto owner = std::make_shared<test_owner>(dm.reader());
        auto d = owner->make_client();
        d->configure(config(false));
        checked(d->raw->set_page_cache_held(4 * GiB));
        require(d->state().page_cache_held == 4 * GiB, "page_cache: discrete context dropped page_cache_held");
        std::vector<int> order;
        checked(d->raw->set_page_cache_reclaimer([&](uint64_t) {
            order.push_back(0);
            checked(d->raw->set_page_cache_held(0));
            return true;
        }));
        actions reclaim;
        reclaim.reclaim_cache = [&](uint64_t) { order.push_back(3); return true; };
        d->set_reclaimer(reclaim);
        auto t = d->take(2 * GiB, 0, requester::ram_cache, false, allocation_class::tracked);
        require(!t && order == std::vector<int>({0, 3}),
            "page_cache: discrete host did not invoke Step 0 before reclaim_cache");
        order.clear();
        auto tg = d->take(2 * GiB, 0, requester::gpu_tier, false, allocation_class::tracked);
        require(!tg && order == std::vector<int>({0}),
            "page_cache: discrete host gpu_tier did not invoke Step 0");
    }

    // 3. clear_page_cache_reclaimer() and close() wait for in-flight page_cache_reclaimer runs.
    {
        files f; f.limit = 8 * GiB; f.current = 8 * GiB; f.available = 0;
        auto owner = std::make_shared<test_owner>(f.reader());
        auto a = owner->make_client(), b = owner->make_client();
        a->configure(config(true)); b->configure(config(true));
        std::promise<void> entered, release; auto proceed = release.get_future();
        checked(a->raw->set_page_cache_reclaimer([&](uint64_t) {
            entered.set_value();
            proceed.wait();
            return false;
        }));
        std::atomic<bool> cleared{false};
        std::thread taker([&] { (void) a->raw->take(1 * GiB, 0, requester::ram_cache); });
        entered.get_future().wait();
        (void) b->measure(0); // arbiter mutex must NOT be held during page_cache_reclaimer
        std::thread clearer([&] { a->raw->clear_page_cache_reclaimer(); cleared = true; });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        require(!cleared.load(), "clear_page_cache_reclaimer returned while callback was in flight");
        release.set_value();
        taker.join();
        clearer.join();
        require(cleared.load(), "clear_page_cache_reclaimer did not finish after callback returned");
    }
}

static void page_cache_proactive_trim() {
    files f;
    f.limit = 16 * GiB;
    f.current = 2 * GiB;
    f.available = 14 * GiB; // floor = 512 MiB -> surplus(0) = 13.5 GiB
    auto owner = std::make_shared<test_owner>(f.reader());
    auto c = owner->make_client();
    c->configure(config(true));

    checked(c->raw->set_page_cache_held(8 * GiB));
    require(c->measure(0).surplus() == 13 * GiB + 512 * MiB,
        "proactive_trim: page_cache_held reduced surplus()");

    std::vector<uint64_t> trim_calls;
    bool higher_reclaim_ran = false;
    checked(c->raw->set_page_cache_reclaimer([&](uint64_t bytes) {
        trim_calls.push_back(bytes);
        // Re-entering arbiter methods proves arbiter::mutex is NOT held during proactive trim.
        const uint64_t held = c->state().page_cache_held;
        const uint64_t next = held > bytes ? held - bytes : 0;
        checked(c->raw->set_page_cache_held(next));
        checked(c->raw->note_known_memory_change());
        return true;
    }));
    actions higher;
    higher.reclaim_tier = [&](uint64_t) { higher_reclaim_ran = true; return true; };
    higher.reclaim_cache = [&](uint64_t) { higher_reclaim_ran = true; return true; };
    c->set_reclaimer(higher);

    // Fitting take that leaves surplus >= page_cache_held (11.5 GiB >= 8 GiB): no trim!
    {
        auto t = c->take(2 * GiB);
        require(bool(t) && trim_calls.empty() && !higher_reclaim_ran,
            "proactive_trim: trimmed when surplus still covered page_cache_held");
        t.cancel();
    }

    // Fitting take(10 GiB) leaves surplus = 3.5 GiB < 8 GiB -> proactively trims 4.5 GiB!
    {
        auto t = c->take(10 * GiB);
        require(bool(t) && !higher_reclaim_ran, "proactive_trim: fitting take failed or touched higher tiers");
        require(trim_calls.size() == 1 && trim_calls[0] == 4 * GiB + 512 * MiB,
            "proactive_trim: take() did not trim exact excess (page_cache_held - surplus)");
        require(c->state().page_cache_held == 3 * GiB + 512 * MiB,
            "proactive_trim: page_cache_held not updated after proactive trim");
        t.cancel();
    }

    // Fitting make_room(11 GiB) with page_cache_held = 8 GiB leaves surplus = 2.5 GiB -> trims 5.5 GiB!
    {
        trim_calls.clear();
        checked(c->raw->set_page_cache_held(8 * GiB));
        const auto r = checked(c->raw->make_room(11 * GiB));
        require(r.fits() && !higher_reclaim_ran, "proactive_trim: make_room failed or touched higher tiers");
        require(trim_calls.size() == 1 && trim_calls[0] == 5 * GiB + 512 * MiB,
            "proactive_trim: make_room() did not trim exact excess (page_cache_held - surplus)");
        require(c->state().page_cache_held == 2 * GiB + 512 * MiB,
            "proactive_trim: page_cache_held not updated after make_room trim");
    }

    // take(0) must never measure or trigger proactive trim.
    {
        trim_calls.clear();
        f.available = 2 * GiB;
        checked(c->raw->set_page_cache_held(8 * GiB));
        auto z = c->take(0);
        require(bool(z) && trim_calls.empty(), "proactive_trim: take(0) triggered proactive trim");
        z.cancel();
    }
}

static void ple_warmer_self_accounting_reclaim_and_stop() {
    const long page_long = sysconf(_SC_PAGESIZE);
    require(page_long > 0, "ple_warmer: sysconf(_SC_PAGESIZE) failed");
    const size_t page = size_t(page_long);
    const size_t total_bytes = 32 * MiB;
    const size_t n_pages = total_bytes / page;

    char path[64] = "/tmp/test-ple-warmer-XXXXXX";
    const int fd = mkstemp(path);
    require(fd >= 0, "ple_warmer: mkstemp failed");
    struct temp_guard {
        const char * p;
        int f;
        void * map = MAP_FAILED;
        size_t len = 0;
        ~temp_guard() {
            if (map != MAP_FAILED) { munmap(map, len); }
            if (f >= 0) { close(f); }
            unlink(p);
        }
    } guard{ path, fd, MAP_FAILED, total_bytes };

    std::vector<uint8_t> data(total_bytes);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = uint8_t((i * 17 + 5) & 0xFF);
    }
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = write(fd, data.data() + written, data.size() - written);
        require(n > 0, "ple_warmer: fixture write failed");
        written += size_t(n);
    }
    require(fsync(fd) == 0, "ple_warmer: fsync failed");

    void * mapped = mmap(nullptr, total_bytes, PROT_READ, MAP_SHARED, fd, 0);
    require(mapped != MAP_FAILED, "ple_warmer: mmap failed");
    guard.map = mapped;
    require(posix_madvise(mapped, total_bytes, POSIX_MADV_RANDOM) == 0, "ple_warmer: MADV_RANDOM failed");
    require(madvise(mapped, total_bytes, MADV_DONTNEED) == 0, "ple_warmer: initial MADV_DONTNEED failed");
    require(posix_fadvise(fd, 0, off_t(total_bytes), POSIX_FADV_DONTNEED) == 0, "ple_warmer: initial FADV_DONTNEED failed");

    auto count_resident = [&](size_t start_page, size_t end_page) -> size_t {
        std::vector<unsigned char> vec(n_pages, 0);
        require(mincore(mapped, total_bytes, vec.data()) == 0, "ple_warmer: mincore failed");
        size_t resident = 0;
        for (size_t i = start_page; i < end_page; ++i) {
            if (vec[i] & 1u) { ++resident; }
        }
        return resident;
    };
    require(count_resident(0, n_pages) == 0, "ple_warmer: fixture did not start cold");

    // Configure arbiter with surplus = 1 GiB + 8 MiB (safety_margin = 1 GiB -> target = 8 MiB).
    // Note f.available stays invariant as clean file pages are warmed, verifying self-accounting!
    files f;
    f.limit = 16 * GiB;
    f.current = 1 * GiB;
    f.available = 1 * GiB + 512 * MiB + 8 * MiB; // floor = 512 MiB -> surplus = 1 GiB + 8 MiB
    auto owner = std::make_shared<test_owner>(f.reader());
    auto c = owner->make_client();
    c->configure(config(true));

    std::atomic<uint64_t> model_warmed{0};
    std::atomic<bool> sink_busy{true};

    ssd::ple_warmer_options opts;
    opts.chunk_bytes = 2 * MiB;
    opts.min_target_bytes = 4 * MiB;
    opts.min_safety_margin_bytes = 1 * GiB;
    opts.reclaim_cooldown = std::chrono::milliseconds(30);
    opts.busy_poll_interval = std::chrono::milliseconds(5);

    ssd::ple_warmer warmer(
        { { path, 0, total_bytes } },
        c->raw.get(),
        [&](size_t region_idx, size_t rel_offs, size_t len) {
            require(region_idx == 0, "ple_warmer: unexpected region_idx");
            const bool m_ok = madvise(static_cast<uint8_t *>(mapped) + rel_offs, len, MADV_DONTNEED) == 0;
            const bool f_ok = posix_fadvise(fd, off_t(rel_offs), off_t(len), POSIX_FADV_DONTNEED) == 0;
            return m_ok && f_ok;
        },
        [&](size_t region_idx, uint64_t bytes) {
            require(region_idx == 0, "ple_warmer: unexpected region_idx in set_warmed");
            model_warmed.store(bytes, std::memory_order_release);
        },
        [&]() { return sink_busy.load(std::memory_order_acquire); },
        opts);

    checked(c->raw->set_page_cache_reclaimer([&](uint64_t bytes) {
        return warmer.reclaim(bytes);
    }));

    // While SSD streaming sink is busy, warmer must defer.
    warmer.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    require(warmer.warmed_bytes() == 0, "ple_warmer: warmed while busy_fn was true");

    // Release busy flag: self-accounting must stop cleanly at target = surplus - safety_margin = 8 MiB!
    sink_busy.store(false, std::memory_order_release);
    require(warmer.wait_idle(std::chrono::seconds(5)), "ple_warmer: did not reach idle");
    require(warmer.warmed_bytes() == 8 * MiB, "ple_warmer: did not stop at surplus - safety_margin (8 MiB)");
    require(model_warmed.load(std::memory_order_acquire) == 8 * MiB, "ple_warmer: model_warmed mismatch");
    require(c->state().page_cache_held == 8 * MiB, "ple_warmer: arbiter page_cache_held mismatch");
    require(count_resident(0, (8 * MiB) / page) == (8 * MiB) / page,
        "ple_warmer: warmed prefix pages were not resident in mincore()");
    // Leave allowance after 8 MiB for Linux POSIX_FADV_SEQUENTIAL kernel readahead (2x read_ahead_kb, up to 8-12 MiB).
    require(count_resident((20 * MiB) / page, n_pages) == 0,
        "ple_warmer: unwarmed far tail pages became resident");

    // Trigger proactive trim via arbiter take() leaving surplus = 4 MiB < 8 MiB -> trims 4 MiB tail.
    {
        auto t = c->take(1 * GiB + 4 * MiB);
        require(bool(t), "ple_warmer: fitting take failed");
        require(warmer.warmed_bytes() == 4 * MiB, "ple_warmer: proactive trim did not peel 4 MiB tail");
        require(model_warmed.load(std::memory_order_acquire) == 4 * MiB, "ple_warmer: model_warmed after trim mismatch");
        require(c->state().page_cache_held == 4 * MiB, "ple_warmer: page_cache_held after trim mismatch");
        require(count_resident(0, (4 * MiB) / page) == (4 * MiB) / page,
            "ple_warmer: retained 4 MiB prefix was evicted");
        require(count_resident((4 * MiB) / page, (8 * MiB) / page) == 0,
            "ple_warmer: reclaimed 4 MiB tail stayed resident in page cache");
        t.cancel();
    }

    // Increase surplus so entire 32 MiB fits, wait past cooldown, resume(), and verify full warm.
    f.available = 1 * GiB + 512 * MiB + total_bytes;
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    warmer.resume();
    require(warmer.wait_idle(std::chrono::seconds(5)), "ple_warmer: did not complete after resume");
    require(warmer.warmed_bytes() == total_bytes, "ple_warmer: did not warm entire file after resume");
    require(c->state().page_cache_held == total_bytes, "ple_warmer: page_cache_held after resume mismatch");
    require(count_resident(0, n_pages) == n_pages, "ple_warmer: not all pages resident after full warm");

    // Clear reclaimer FIRST, then stop(): verify fast join and clean eviction of all pages!
    c->raw->clear_page_cache_reclaimer();
    warmer.stop();
    require(warmer.warmed_bytes() == 0, "ple_warmer: warmed_bytes non-zero after stop");
    require(model_warmed.load(std::memory_order_acquire) == 0, "ple_warmer: model_warmed non-zero after stop");
    require(c->state().page_cache_held == 0, "ple_warmer: page_cache_held non-zero after stop");
    require(count_resident(0, n_pages) == 0, "ple_warmer: pages stayed resident after stop()");
}

static void reclaimable_file_accounting_and_ple_warmer() {
    const size_t total_bytes = 24 * MiB;
    char path[64] = "/tmp/test-ple-reclaim-XXXXXX";
    const int fd = mkstemp(path);
    require(fd >= 0, "reclaimable_file: mkstemp failed");
    struct temp_guard {
        const char * p;
        int f;
        ~temp_guard() {
            if (f >= 0) { close(f); }
            unlink(p);
        }
    } guard{ path, fd };

    std::vector<uint8_t> data(total_bytes, 0x5Au);
    size_t written = 0;
    while (written < data.size()) {
        const ssize_t n = write(fd, data.data() + written, data.size() - written);
        require(n > 0, "reclaimable_file: fixture write failed");
        written += size_t(n);
    }

    // 1. reclaimable_file == 0 (macOS below vm_page_filecache_min): warming drops `available` 1:1
    //    (free pages move into protected file cache). ple_warmer must NOT double-count cur_warmed_total,
    //    and arbiter trim_page_cache() must NOT spuriously evict held pages when surplus > 0.
    {
        std::atomic<uint64_t> avail_bytes{ 1 * GiB + 512 * MiB + 12 * MiB }; // initial surplus = 1 GiB + 12 MiB
        std::atomic<uint64_t> active_file{ 0 };
        std::atomic<uint64_t> inactive_file{ 0 };
        auto reader = [&](const std::string & p, std::string & text) -> bool {
            if (p == "/proc/self/cgroup") { text = "0::/fixture\n"; return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.max") { text = std::to_string(16 * GiB); return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.current") { text = std::to_string(1 * GiB); return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.stat") {
                text = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                return true;
            }
            if (p == "/proc/meminfo") {
                text = "MemAvailable: " + std::to_string(avail_bytes.load() / 1024) + " kB\n"
                       "Active(file): " + std::to_string(active_file.load() / 1024) + " kB\n"
                       "Inactive(file): " + std::to_string(inactive_file.load() / 1024) + " kB\n";
                return true;
            }
            return false;
        };

        auto owner = std::make_shared<test_owner>(reader);
        auto c = owner->make_client();
        c->configure(config(true));

        const room r0 = c->measure(0, true);
        require(r0.reclaimable_file == 0, "reclaimable_file: expected 0 when Active/Inactive(file) are 0");

        std::atomic<uint64_t> prev_warmed{ 0 };
        ssd::ple_warmer_options opts;
        opts.chunk_bytes = 2 * MiB;
        opts.min_target_bytes = 4 * MiB;
        opts.min_safety_margin_bytes = 1 * GiB;
        opts.reclaim_cooldown = std::chrono::milliseconds(10);

        ssd::ple_warmer warmer(
            { { path, 0, total_bytes } },
            c->raw.get(),
            [&](size_t, size_t, size_t len) {
                // Dropping clean file pages below filecache_min returns them to free -> available rises 1:1.
                avail_bytes.fetch_add(len);
                return true;
            },
            [&](size_t, uint64_t new_warmed) {
                const uint64_t old_w = prev_warmed.exchange(new_warmed);
                if (new_warmed > old_w) {
                    // Warming below filecache_min reduces available 1:1.
                    avail_bytes.fetch_sub(new_warmed - old_w);
                }
            },
            {},
            opts);

        checked(c->raw->set_page_cache_reclaimer([&](uint64_t bytes) {
            return warmer.reclaim(bytes);
        }));

        warmer.start();
        require(warmer.wait_idle(std::chrono::seconds(5)), "reclaimable_file==0: warmer did not reach idle");
        // Without double-counting, all 12 MiB above safety_margin is warmed (old bug stopped at 6 MiB!).
        require(warmer.warmed_bytes() == 12 * MiB,
            "reclaimable_file==0: warmer double-counted warmed pages below filecache_min");
        require(c->state().page_cache_held == 12 * MiB,
            "reclaimable_file==0: page_cache_held mismatch");

        // A fitting allocation leaving real surplus = 4 MiB (< 12 MiB held) must NOT proactively evict
        // when reclaimable_file == 0, because the 12 MiB is already deducted from surplus()!
        {
            auto t = c->take(1 * GiB - 4 * MiB);
            require(bool(t), "reclaimable_file==0: fitting take failed");
            require(warmer.warmed_bytes() == 12 * MiB,
                "reclaimable_file==0: proactive trim spuriously evicted PLE when reclaimable_file == 0");
            t.cancel();
        }

        // Partial reclaimable_file (8 MiB out of 12 MiB held is counted in surplus):
        // fitting take leaving surplus = 4 MiB trims exact excess 8 - 4 = 4 MiB (leaving 8 MiB warmed).
        {
            active_file.store(4 * MiB);
            inactive_file.store(4 * MiB);
            const room r_part = c->measure(0, true);
            require(r_part.reclaimable_file == 8 * MiB, "reclaimable_file: expected 8 MiB sum");
            auto t = c->take(1 * GiB - 4 * MiB);
            require(bool(t), "reclaimable_file partial: fitting take failed");
            require(warmer.warmed_bytes() == 8 * MiB,
                "reclaimable_file partial: proactive trim did not trim exact (min(held, reclaimable_file) - surplus)");
            t.cancel();
        }

        // Actual shortage (!fits()) STILL runs Step 0 and evicts PLE even when reclaimable_file == 0!
        {
            active_file.store(0);
            inactive_file.store(0);
            avail_bytes.store(512 * MiB + 2 * MiB); // surplus = 2 MiB; requesting 6 MiB triggers Step 0 reclaim!
            auto t = c->take(6 * MiB, 0, requester::ram_cache, false, allocation_class::tracked);
            require(bool(t), "reclaimable_file==0: Step 0 reclaim did not free held PLE under shortage");
            require(warmer.warmed_bytes() == 0, "reclaimable_file==0: Step 0 did not evict PLE");
            t.cancel();
        }

        c->raw->clear_page_cache_reclaimer();
        warmer.stop();
    }

    // 2. reclaimable_file >= warmed (Linux / macOS above vm_page_filecache_min):
    //    available stays invariant while warming, so full self-accounting caps warmed_bytes at surplus - safety_margin.
    {
        std::atomic<uint64_t> avail_bytes{ 1 * GiB + 512 * MiB + 10 * MiB }; // surplus = 1 GiB + 10 MiB
        std::atomic<uint64_t> active_file{ 128 * MiB };
        std::atomic<uint64_t> inactive_file{ 128 * MiB };
        auto reader = [&](const std::string & p, std::string & text) -> bool {
            if (p == "/proc/self/cgroup") { text = "0::/fixture\n"; return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.max") { text = std::to_string(16 * GiB); return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.current") { text = std::to_string(1 * GiB); return true; }
            if (p == "/sys/fs/cgroup/fixture/memory.stat") {
                text = "active_file 0\ninactive_file 0\nfile 0\nworkingset_refault_file 0\n";
                return true;
            }
            if (p == "/proc/meminfo") {
                text = "MemAvailable: " + std::to_string(avail_bytes.load() / 1024) + " kB\n"
                       "Active(file): " + std::to_string(active_file.load() / 1024) + " kB\n"
                       "Inactive(file): " + std::to_string(inactive_file.load() / 1024) + " kB\n";
                return true;
            }
            return false;
        };

        auto owner = std::make_shared<test_owner>(reader);
        auto c = owner->make_client();
        c->configure(config(true));

        const room r0 = c->measure(0, true);
        require(r0.reclaimable_file == 256 * MiB, "reclaimable_file>=warmed: expected 256 MiB from meminfo");

        ssd::ple_warmer_options opts;
        opts.chunk_bytes = 2 * MiB;
        opts.min_target_bytes = 4 * MiB;
        opts.min_safety_margin_bytes = 1 * GiB;
        opts.reclaim_cooldown = std::chrono::milliseconds(10);

        ssd::ple_warmer warmer(
            { { path, 0, total_bytes } },
            c->raw.get(),
            [](size_t, size_t, size_t) { return true; },
            {},
            {},
            opts);

        checked(c->raw->set_page_cache_reclaimer([&](uint64_t bytes) {
            return warmer.reclaim(bytes);
        }));

        warmer.start();
        require(warmer.wait_idle(std::chrono::seconds(5)), "reclaimable_file>=warmed: warmer did not reach idle");
        require(warmer.warmed_bytes() == 10 * MiB,
            "reclaimable_file>=warmed: full self-accounting did not stop at surplus - safety_margin (10 MiB)");

        // Fitting take leaving surplus = 4 MiB (< 10 MiB held <= 256 MiB reclaimable_file) trims exact 6 MiB.
        {
            auto t = c->take(1 * GiB + 6 * MiB);
            require(bool(t), "reclaimable_file>=warmed: fitting take failed");
            require(warmer.warmed_bytes() == 4 * MiB,
                "reclaimable_file>=warmed: proactive trim did not peel exact 6 MiB excess");
            t.cancel();
        }

        c->raw->clear_page_cache_reclaimer();
        warmer.stop();
    }
}

static void ple_warmer_discrete_margin_and_atomic_watermarks() {
    const long page_long = sysconf(_SC_PAGESIZE);
    require(page_long > 0, "discrete_margin: sysconf(_SC_PAGESIZE) failed");
    const size_t page = size_t(page_long);

    // Default options preserve UMA 1 GiB safety margin clamped to floor.
    {
        const ssd::ple_warmer_options defaults;
        require(defaults.min_safety_margin_bytes == 1 * GiB, "discrete_margin: default margin changed");
        require(defaults.clamp_margin_to_floor, "discrete_margin: default clamp_margin_to_floor must stay true");
    }

    const size_t reg0_bytes = 12 * MiB;
    const size_t reg1_offs  = reg0_bytes + 192; // unaligned start to check region_rel_start()
    const size_t reg1_bytes = 8 * MiB;
    const size_t total_file = reg1_offs + reg1_bytes;

    char path[64] = "/tmp/test-ple-discrete-XXXXXX";
    const int fd = mkstemp(path);
    require(fd >= 0, "discrete_margin: mkstemp failed");
    struct temp_guard {
        const char * p;
        int f;
        ~temp_guard() {
            if (f >= 0) { close(f); }
            unlink(p);
        }
    } guard{ path, fd };

    std::vector<uint8_t> chunk(1 * MiB, 0x3Cu);
    size_t written = 0;
    while (written < total_file) {
        const size_t to_write = std::min(chunk.size(), total_file - written);
        const ssize_t n = write(fd, chunk.data(), to_write);
        require(n > 0, "discrete_margin: fixture write failed");
        written += size_t(n);
    }

    // floor = 512 MiB; available = 512 MiB + 256 MiB + 8 MiB => surplus = 264 MiB.
    files f;
    f.limit = 16 * GiB;
    f.current = 1 * GiB;
    f.available = 512 * MiB + 256 * MiB + 8 * MiB;
    auto owner = std::make_shared<test_owner>(f.reader());
    auto c = owner->make_client();
    c->configure(config(false)); // discrete host

    // 1. With clamp_margin_to_floor = true, safety_margin = max(256 MiB, 512 MiB) = 512 MiB > surplus (264 MiB).
    {
        ssd::ple_warmer_options clamped;
        clamped.chunk_bytes = 2 * MiB;
        clamped.min_target_bytes = 4 * MiB;
        clamped.min_safety_margin_bytes = 256 * MiB;
        clamped.clamp_margin_to_floor = true;
        ssd::ple_warmer warmer({ { path, 0, reg0_bytes } }, c->raw.get(),
            [](size_t, size_t, size_t) { return true; }, {}, {}, clamped);
        warmer.start();
        require(warmer.wait_idle(std::chrono::seconds(5)), "discrete_margin: clamped warmer did not idle");
        require(warmer.warmed_bytes() == 0 && warmer.warmed_bytes(0) == 0,
            "discrete_margin: clamped warmer must not warm when surplus <= floor");
        warmer.stop();
    }

    // 2. With clamp_margin_to_floor = false, safety_margin = 256 MiB => target = 264 - 256 = 8 MiB.
    //    Verify atomic per-region watermark shrinks BEFORE drop_pages runs on both reclaim() and stop().
    {
        ssd::ple_warmer_options opts;
        opts.chunk_bytes = 2 * MiB;
        opts.min_target_bytes = 4 * MiB;
        opts.min_safety_margin_bytes = 256 * MiB;
        opts.clamp_margin_to_floor = false;
        opts.reclaim_cooldown = std::chrono::milliseconds(10);

        ssd::ple_warmer * warmer_ptr = nullptr;
        size_t drop_calls = 0;
        size_t set_calls  = 0;
        ssd::ple_warmer warmer(
            { { path, 0, reg0_bytes }, { path, reg1_offs, reg1_bytes } },
            c->raw.get(),
            [&](size_t region_idx, size_t rel_offs, size_t len) {
                require(warmer_ptr != nullptr, "discrete_margin: null warmer_ptr in drop_pages");
                require(len > 0, "discrete_margin: empty drop_pages slice");
                const uint64_t rel_start = warmer_ptr->region_rel_start(region_idx);
                require(rel_offs >= rel_start, "discrete_margin: drop before rel_start");
                // Critical invariant: atomic watermark must already be <= rel_offs - rel_start before evicting pages.
                require(warmer_ptr->warmed_bytes(region_idx) <= uint64_t(rel_offs) - rel_start,
                    "discrete_margin: warmed_bytes(region_idx) did not shrink before drop_pages");
                ++drop_calls;
                return true;
            },
            [&](size_t region_idx, uint64_t bytes) {
                require(warmer_ptr != nullptr, "discrete_margin: null warmer_ptr in set_warmed");
                require(warmer_ptr->warmed_bytes(region_idx) == bytes,
                    "discrete_margin: atomic watermark out of sync with set_warmed");
                ++set_calls;
            },
            {},
            opts);
        warmer_ptr = &warmer;

        require(warmer.region_rel_start(0) == 0, "discrete_margin: expected rel_start 0 for aligned region 0");
        require(warmer.region_rel_start(1) == page - (reg1_offs % page),
            "discrete_margin: expected page lead pad for unaligned region 1");
        require(warmer.warmed_bytes(99) == 0 && warmer.region_rel_start(99) == 0,
            "discrete_margin: out-of-range region index must return 0");

        warmer.start();
        require(warmer.wait_idle(std::chrono::seconds(5)), "discrete_margin: unclamped warmer did not idle");
        require(warmer.warmed_bytes(0) == 8 * MiB && warmer.warmed_bytes(1) == 0,
            "discrete_margin: unclamped warmer did not hit 8 MiB target above 256 MiB margin");
        require(set_calls >= 4, "discrete_margin: expected set_warmed callbacks during growth");

        require(warmer.reclaim(4 * MiB), "discrete_margin: reclaim(4 MiB) returned false");
        require(warmer.warmed_bytes(0) == 4 * MiB, "discrete_margin: region 0 watermark mismatch after reclaim");
        require(drop_calls == 1, "discrete_margin: expected 1 drop_pages call during reclaim");

        warmer.stop();
        require(warmer.warmed_bytes(0) == 0 && warmer.warmed_bytes(1) == 0,
            "discrete_margin: watermarks non-zero after stop");
        require(drop_calls == 2, "discrete_margin: expected drop_pages call during stop");
    }
}

// Unified Linux file_reserve: bounded by the tightest finite envelope (MemTotal / cgroup memory.max) and
// decayed halfway toward max(file_baseline, live_file) per 30 s quiet interval with no new refaults.
static void file_reserve_cap_and_decay() {
    auto cap_for = [](uint64_t mem_total, uint64_t parent_max, uint64_t child_max) {
        ssd_host_ledger l;
        l.unified = true;
        l.read = [=](const std::string & path, std::string & text) {
            if (path == "/proc/self/cgroup") { text = "0::/parent/child\n"; return true; }
            if (path == "/proc/meminfo") {
                if (!mem_total) { return false; }
                text = "MemTotal: " + std::to_string(mem_total / 1024) + " kB\nMemAvailable: " +
                       std::to_string(mem_total / 2048) + " kB\n";
                return true;
            }
            if (path == "/sys/fs/cgroup/parent/memory.max") {
                text = parent_max ? std::to_string(parent_max) + "\n" : "max\n";
                return true;
            }
            if (path == "/sys/fs/cgroup/parent/child/memory.max") {
                text = child_max ? std::to_string(child_max) + "\n" : "max\n";
                return true;
            }
            return false;
        };
        l.locate();
        return l.file_reserve_cap();
    };
    require(cap_for(4 * GiB, 0, 0) == 256 * MiB, "file_reserve_cap: 4 GiB host");
    require(cap_for(8 * GiB, 0, 0) == 512 * MiB, "file_reserve_cap: 8 GiB host");
    require(cap_for(16 * GiB, 0, 0) == 512 * MiB, "file_reserve_cap: 16 GiB host");
    require(cap_for(32 * GiB, 0, 0) == 512 * MiB, "file_reserve_cap: 32 GiB host");
    require(cap_for(64 * GiB, 0, 0) == 1024 * MiB, "file_reserve_cap: 64 GiB host");
    require(cap_for(128 * GiB, 0, 0) == 1024 * MiB, "file_reserve_cap: 128 GiB host");
    require(cap_for(128 * GiB, 32 * GiB, 0) == 512 * MiB, "file_reserve_cap: tightest parent cgroup binds");
    require(cap_for(128 * GiB, 64 * GiB, 4 * GiB) == 256 * MiB, "file_reserve_cap: tightest child cgroup binds");
    require(cap_for(0, 0, 0) == 512 * MiB, "file_reserve_cap: unreadable envelope fallback");

    // 32 GiB UMA host -> 512 MiB cap. Verify clamping, active refault growth, timer reset, and quiet halving.
    uint64_t mem_total = 32 * GiB;
    uint64_t cg_max = 0;
    uint64_t file_bytes = 64 * MiB;
    uint64_t refault = 0;
    uint64_t clock = 1000ull * 1000000000ull;
    const uint64_t sec = 1000000000ull;

    ssd_host_ledger l;
    l.unified = true;
    l.now_ns = [&] { return clock; };
    l.read = [&](const std::string & path, std::string & text) {
        if (path == "/proc/self/cgroup") { text = "0::/test\n"; return true; }
        if (path == "/proc/meminfo") {
            text = "MemTotal: " + std::to_string(mem_total / 1024) + " kB\nMemAvailable: " +
                   std::to_string((16 * GiB) / 1024) + " kB\n";
            return true;
        }
        if (path == "/sys/fs/cgroup/test/memory.max") {
            text = cg_max ? std::to_string(cg_max) + "\n" : "max\n";
            return true;
        }
        if (path == "/sys/fs/cgroup/test/memory.stat") {
            text = "file " + std::to_string(file_bytes) + "\nworkingset_refault_file " +
                   std::to_string(refault) + "\n";
            return true;
        }
        return false;
    };
    l.locate();
    require(l.update_file_reserve() && l.file_reserve == 64 * MiB && l.file_baseline == 64 * MiB,
        "file_reserve: initial baseline");

    // Massive refault burst clamps at 512 MiB cap (does not grow to ~1.6 GiB+).
    refault += (2 * GiB) / l.page_size;
    clock += 5 * sec;
    require(l.update_file_reserve() && l.file_reserve == 512 * MiB, "file_reserve: burst did not clamp to 512 MiB");

    // Further refaults while already at cap reset the quiet timer without emitting a redundant update.
    clock += 20 * sec;
    refault += 10;
    require(!l.update_file_reserve() && l.file_reserve == 512 * MiB, "file_reserve: redundant update at cap");

    // 29 s after the last refault: still inside the quiet window, no decay.
    clock += 29 * sec;
    require(!l.update_file_reserve() && l.file_reserve == 512 * MiB, "file_reserve: decayed before 30 s quiet window");

    // 30 s after the last refault: excess (512 - 64 = 448 MiB) halves to 224 MiB -> 288 MiB.
    clock += 1 * sec;
    require(l.update_file_reserve() && l.file_reserve == 288 * MiB, "file_reserve: first 30 s halving mismatch");

    // Immediate watcher tick (100 ms later) must not decay again.
    clock += 100 * 1000000ull;
    require(!l.update_file_reserve() && l.file_reserve == 288 * MiB, "file_reserve: decayed twice in one interval");

    // Two quiet intervals with live file_bytes = 200 MiB (> 64 MiB baseline): decays toward 200 MiB.
    file_bytes = 200 * MiB;
    clock += 60 * sec;
    require(l.update_file_reserve() && l.file_reserve == 200 * MiB + ((288 * MiB - 200 * MiB) >> 2),
        "file_reserve: two-interval halving toward live file pages mismatch");

    // When live file_bytes rises above file_reserve, the quiet timer resets so eviction gets a full 30 s grace.
    file_bytes = 300 * MiB;
    clock += 90 * sec;
    require(!l.update_file_reserve() && l.file_reserve == 222 * MiB, "file_reserve: changed while live file > reserve");
    file_bytes = 32 * MiB; // drops below baseline (64 MiB); target is baseline (64 MiB)
    clock += 15 * sec;
    require(!l.update_file_reserve() && l.file_reserve == 222 * MiB, "file_reserve: decayed immediately after file drop");
    clock += 15 * sec;
    require(l.update_file_reserve() && l.file_reserve == 64 * MiB + ((222 * MiB - 64 * MiB) >> 1),
        "file_reserve: did not decay halfway toward baseline after 30 s grace");

    // Long quiet period snaps cleanly down to baseline (never below baseline).
    clock += 30 * 30 * sec;
    require(l.update_file_reserve() && l.file_reserve == 64 * MiB, "file_reserve: did not snap to baseline");
    clock += 60 * sec;
    require(!l.update_file_reserve() && l.file_reserve == 64 * MiB, "file_reserve: dropped below baseline");

    // Tightening cgroup memory.max clamps an already-high initial file_reserve immediately.
    ssd_host_ledger hi;
    hi.unified = true;
    hi.now_ns = [&] { return clock; };
    file_bytes = 900 * MiB;
    hi.read = l.read;
    hi.locate();
    require(hi.update_file_reserve() && hi.file_reserve == 512 * MiB && hi.file_baseline == 512 * MiB,
        "file_reserve: initial file > cap was not clamped");
    cg_max = 4 * GiB; // cap shrinks from 512 MiB to 256 MiB
    require(hi.update_file_reserve() && hi.file_reserve == 256 * MiB,
        "file_reserve: tightened cgroup cap did not clamp file_reserve");
}

// Unified RAM cache paired with a GPU tier (tier_caches == true):
//  1. geometry() clamps auto staging budget to live surplus.
//  2. prefill_headroom drop resets stale geometry and suppresses !arena pending_bytes() to 0 until decode.
//  3. regrow() drops empty auto_budget geometry so decode re-learns it once room returns.
static void tier_cache_budget_cap_and_prefill_headroom() {
    files f;
    f.limit = 32 * GiB;
    f.current = 1 * GiB;
    f.available = 512 * MiB + 16 * MiB; // floor = 512 MiB -> surplus = 16 MiB
    auto owner = std::make_shared<process_arbiter>(f.reader());
    auto client = checked(owner->make_client());
    expert_cache_options options;
    options.host = client.get();
    options.budget = config(true);
    options.gpu_tier = true;
    options.cache_policy = "lru";
    options.cache_allocation = "uniform";
    options.cache_keep = true;
    options.cache_partial_reclaim = true;
    expert_cache cache(options);
    require(cache.tier_caches && !cache.room_sized(), "tier_cache fixture must set tier_caches && !room_sized");

    const int32_t layers[2] = { 0, 1 };
    const uint64_t read[3] = { 128 * 1024, 128 * 1024, 128 * 1024 }; // 384 KiB per slot
    cache.staging_per_layer = 64; // wants 48 MiB staging across 2 layers
    cache.configure(expert_cache::auto_budget, layers, 2, 128, read, 128);

    // 1. Live surplus is 16 MiB (< 48 MiB staging budget): geometry() must clamp to <= 16 MiB.
    double us = 0;
    const size_t loaded = cache.reserve_at_load(4, 1, us);
    require(loaded > 0 && cache.arena != nullptr, "tier_cache: reserve_at_load failed under 16 MiB surplus");
    require(cache.stats.capacity_bytes <= 16 * MiB, "tier_cache: geometry did not cap staging budget to live surplus");
    const uint64_t before_drop_cap = cache.stats.capacity_bytes;

    // 2. Pressure below floor during prefill_headroom check releases arena, drops stale geometry,
    //    and suppresses pending_bytes() to 0 across repeated prefill phase begins.
    f.available = 256 * MiB; // below 512 MiB floor -> room_pressure
    cache.begin(1, 0, false);
    require(cache.arena == nullptr && cache.entries.empty() && cache.stride == 0,
        "tier_cache: prefill_headroom drop did not clear arena and stale geometry");
    require(cache.stats.capacity_bytes == 0 && cache.stats.enabled_bytes == 0,
        "tier_cache: prefill_headroom drop left stale capacity/enabled bytes");
    require(cache.pending_bytes() == 0,
        "tier_cache: pending_bytes stayed non-zero after prefill_headroom drop");
    cache.begin(1, 0, false); // second prefill chunk keeps demand suppressed
    require(cache.pending_bytes() == 0,
        "tier_cache: second prefill begin cleared demand suppression");

    // 3. Returning to decode clears demand suppression and re-exposes staging demand.
    f.available = 512 * MiB + 64 * MiB;
    cache.begin(1, 1, true);
    require(!cache.demand_suppressed && cache.pending_bytes() > before_drop_cap,
        "tier_cache: decode begin did not restore staging demand");

    // 4. Empty geometry learned when surplus < 1 slot is dropped by regrow() once room returns.
    f.available = 512 * MiB + 128 * 1024; // room_ok, smaller than one 384 KiB slot
    require(cache.geometry(4) && cache.stride > 0 && cache.entries.empty(),
        "tier_cache: expected empty geometry when surplus < 1 slot");
    f.available = 512 * MiB + 64 * MiB;
    cache.regrow("prefill");
    require(cache.stride == 0, "tier_cache: regrow did not drop empty auto_budget geometry");
    require(cache.geometry(4) && cache.stats.capacity_bytes > before_drop_cap,
        "tier_cache: geometry did not re-size after regrow dropped empty geometry");
}

int main() {
    try {
        serial_equivalence(); holds_and_pending(); races_and_reclaim(); process_reserves_and_rollback();
        interval_isolation_and_close(); close_waits_for_reclaimer();
        result_errors_and_tracked_allocations(); unified_device_held(); reclaim_order(); needed_allocations();
        pass_while_others_take_memory(); margin_learning(); zero_takes_measure_nothing(); cache_load_at_full_boost();
        discrete_cma_and_boost_oom_guard(); gpus_in_use(); homes_device_held_and_reclaimer();
        envelope_surplus_terms(); page_cache_reclaimer_step0_and_lifecycle(); page_cache_proactive_trim();
        ple_warmer_self_accounting_reclaim_and_stop(); reclaimable_file_accounting_and_ple_warmer();
        ple_warmer_discrete_margin_and_atomic_watermarks();
        file_reserve_cap_and_decay(); tier_cache_budget_cap_and_prefill_headroom();
        std::cout << "host arbiter: serial equations, holds, atomic tickets, reclaim order, needed allocations, a prompt pass while others take memory, margin learning, interval, close, unified device gates, unmeasured takes of nothing, the cache's load step at the full boost, discrete CMA/boost OOM guard, the GPUs in use, envelope surplus, page-cache Step 0/proactive trim, PLE warmer, discrete margin/watermarks, reclaimable_file accounting, file_reserve cap/decay, and tier_cache headroom passed\n";
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
