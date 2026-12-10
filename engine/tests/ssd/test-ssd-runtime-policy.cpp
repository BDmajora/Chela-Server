// Numeric policy contract: no backend, model, file, cache or worker is needed.
#include "../../ggml/src/ggml-ssd/place/runtime-policy.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>

using namespace ssd::place;
static void check(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "runtime policy: %s\n", message); std::exit(1); }
}
static bool near(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); }

static void learning_contract() {
    decode_learning s;
    observe_expert(s, {100, 40, true, false});
    check(s.cpu_expert_us == 100 && s.early == .4 && s.cpu_alone_us == 100, "first expert supplies unscaled priors");
    observe_expert(s, {200, 100, true, true});
    check(s.cpu_expert_us == 110 && near(s.early, .41) && s.cpu_shared_us == 200 && s.cpu_moved() == 2,
        "per-expert updates preserve EMA and shared-DRAM slowdown");
    observe_read_rate(s, 1000, 10); observe_read_rate(s, 3000, 10);
    check(s.read_bytes_per_us == 120, "I/O observation updates rate after completion");
    observe_read_rate(s, 1, 0);
    check(s.read_bytes_per_us == 120, "zero-duration reads cannot train rate");
    check(observe_layer(s, 1000000, 10, 100, 80) == 0, "fixed lane overhead is nonnegative");
    for (int i = 1; i < 70; ++i) { observe_layer(s, uint64_t(i + 1) * 1000000, i + 10, 100, 110); }
    check(s.reads.size() == 64 && s.reads.front().first == 7 && s.reads.back().first == 70, "drive fit retains the last64 reading layers");
    const size_t before = s.reads.size(); observe_layer(s, 0, 99, 100, 110);
    check(s.reads.size() == before, "cache-only layers cannot evict read observations");

    // 0.7 CPUs of other work over 10 s, the counters within 0.5 CPU-s: one CPU stays with it.
    check(decode_reserve(0, 7e9, 10e9, 0.5e9) == 1, "measured other work rounds up to whole CPUs");
    check(decode_reserve(0, 0.2e9, 10e9, 0.1e9) == 1 && decode_reserve(3, 0, 10e9, 0) == 0, "any work keeps a CPU, none keeps none");
    // A band across a whole CPU (0.95..1.05) keeps the current choice; a narrower one decides.
    check(decode_reserve(1, 10e9, 10e9, 0.5e9) == 1 && decode_reserve(2, 10e9, 10e9, 0.5e9) == 2, "a straddling band keeps the choice");
    check(decode_reserve(1, 15e9, 10e9, 0.5e9) == 2, "a band past a whole CPU moves the choice");
    check(decode_reserve(2, 1e9, 0, 0) == 2, "no wall time measured keeps the choice");
    check(decode_participants(18, 18, 1) == 17 && decode_participants(16, 61, 2) == 16 && decode_participants(4, 4, 9) == 1,
          "decode keeps its pool within the CPUs the reserve leaves, and at least one thread");
}

static void prefetch_contract() {
    // the next routed layer (5) and the layer the hint names
    auto p = plan_prefetch(5, 5, 5, 2, false);
    check(p.hinted && p.layer == 5 && p.ranks == 2 && p.open_gate, "prefetch preserves prefix rank order and idle gate");
    check(plan_prefetch(5, 5, 5, 0, true).ranks == 0, "depth0 records hints but schedules no reads");
    check(!plan_prefetch(5, 6, 5, 2, true).hinted, "mismatched hints do not schedule a later layer");
    check(!plan_prefetch(-1, -1, 5, 2, true).hinted, "after the last routed layer nothing is hinted");
    auto rank = plan_prefetch_rank(7, false, true, 0, 2);
    check(!rank.novel && rank.request && !rank.skipped, "cached candidate still reaches executor reservation and skip feedback");
    rank = plan_prefetch_rank(7, true, false, 0, 2);
    check(!rank.novel && !rank.request && rank.skipped, "GPU-held rank skips source resolution");
    rank = plan_prefetch_rank(7, false, false, 3, 2);
    check(rank.novel && !rank.request && !rank.skipped, "ranks past depth remain counted without requests");
    check(!plan_prefetch_rank(-1, false, false, 0, 2).request, "invalid expert never reaches resolver");
    // A read pays its use probability where the window outlasts it, p - r where the window ends with a share r of it
    // left, p - 1 where it ends after the read's issue and before the drive gets to it, nothing where it ends before
    // the issue; no window seen: p. The rule of succession gives one half without evidence.
    const std::vector<std::pair<double, double>> long_windows = {{5000, 1}}, short_windows = {{500, 3}, {5000, 1}};
    check(near(prefetch_read_value(.6, 0, 0, 1000, long_windows), .6), "a read the window covers is worth its use");
    check(near(prefetch_read_value(.6, 0, 0, 1000, {{500, 1}}), .1), "a read the window ends halfway through is worth p - 1/2");
    check(near(prefetch_read_value(.6, 1000, 1000, 1000, {{500, 1}}), 0), "a read the window ends before is dropped at no cost");
    check(near(prefetch_read_value(.4, 0, 0, 1000, short_windows), (3 * -.1 + .4) / 4), "the windows are weighed by how often they occur");
    check(near(prefetch_read_value(.7, 0, 0, 1000, {}), .7), "no window seen: the read is worth its use");
    check(near(prefetch_read_value(.6, 0, 1000, 1000, {{500, 1}}), -.4),
          "a read issued but not reached when the window ends is all left to finish: p - 1");
    check(near(prefetch_read_value(.6, 1000, 2000, 1000, {{500, 1}}), 0), "a read the window ends before its issue costs nothing");
    check(near(prefetch_read_value(.9, 0, 1000, 1000, {{500, 1}, {1500, 1}, {2500, 1}}), (-.1 + .4 + .9) / 3),
          "a read in flight behind others: queued, half read and read windows");
    check(near(prefetch_read_value(.25, 0, 0, 1000, {{600, 1}}, .6), .03), "a partial wrong read competes only when the target has demand");
    check(near(prefetch_read_value(.25, 0, 1000, 1000, {{500, 1}}, .6), -.3), "a queued wrong read competes at its full remaining length when there is demand");
    check(near(prefetch_read_value(1, 0, 0, 1000, {{600, 1}}, 1), .6), "a sure hit saves the completed part");
    check(near(prefetch_read_value(.25, 0, 0, 1000, long_windows, 1), .25), "a finished read gets its original benefit");
    check(near(prefetch_read_value(.25, 1000, 1000, 1000, {{500, 1}}, 1), 0), "an unissued read costs nothing");
    check(best_read_run({.5, -.2, -.2, .6}) == 4 && best_read_run({.5, -.4, .1}) == 1 && best_read_run({-.1, .3}) == 2 &&
          best_read_run({-.1}) == 0 && best_read_run({}) == 0, "a plan keeps the run of reads worth the most");
    check(near(prefetch_use_probability(0, 0), .5) && near(prefetch_use_probability(9, 10), 10.0 / 12),
          "use probability by the rule of succession");
}

static void placement_contract() {
    cost_lines prior, cost;
    decode_learning decode; prefill_learning prefill;
    lane_measurement measured = {2, 3, 4, 5, 1, 100, 200, 7, true};
    lane_geometry lane = {4096, 2048, false, false};
    auto t = make_table(cost, prior, decode, prefill, measured, lane, 1, 4096);
    check(t.cpu_one_us == 291 && t.vector.device.call_us == 2 && t.vector.moved.expert_us == 5,
        "unknown CPU expert uses configured prior with measured vector lanes");
    check(t.in_place && t.route_us == 0 && near(t.token_us, .6144), "decode has no route transfers and retains row geometry prior");
    t = make_table(cost, prior, decode, prefill, measured, lane, 32, 4096);
    check(!t.in_place && near(t.route_us, .4096), "non-batched capability cannot promise grouped in-place reads");
    lane.batched = lane.in_place = true;
    check(make_table(cost, prior, decode, prefill, measured, lane, 32, 0).in_place, "batched capability enables grouped in-place evaluation");

    t.cpu_one_us = 100; t.vector.device = {0,1,0}; t.vector.moved = {0,1,0};
    t.link_busy_us = 0; t.in_place = false; t.locked_us_per_mb = 1;
    std::vector<ssd_place_item> items(3);
    for (auto & x : items) { x.routes = 1; x.mb = .01; x.locked = x.movable = x.needs_slot = true; }
    std::vector<double> pending(3, 0); pending[1] = .001;
    decode_plan plan; describe_decode(plan, items, pending);
    check(plan.ram == 3 && plan.pending == 1 && plan.locked == 3, "pending prefetch is explicit workload input");
    ssd_place_limits limits; limits.slots = 1;
    auto placed = plan_decode(plan, t, 4, items, limits);
    check(plan.valid && plan.moves == 1 && placed.moved.size() == 1 && plan.gpu[placed.moved[0]], "device-slot limit constrains actual GPU plan");
    items[0].locked = items[1].locked = items[2].locked = false;
    const auto locks = plan_locks(t, 4, items, limits, 300);
    check(locks.considered && !locks.requests.empty() && locks.saved_us > 0, "page-lock plan contains request indices and saved time only");
    const auto use = miss_costs(1, 100, 600, true, 80), hidden = miss_costs(4, 100, 200, false, 80);
    check(near(use.ram_us, 80) && near(use.drive_us, 600), "a use from RAM costs the in-place compute, one from the drive its share of the reads");
    check(near(hidden.ram_us, 100) && near(hidden.drive_us, 100), "a use from the drive costs no less than its compute");

    std::vector<prefill_expert> experts = {{9,false,true,true,1024},{2,false,true,true,1024},{1,false,false,false,1024}};
    std::vector<int> routes = {4,4,4}; std::vector<ssd_place_item> empty;
    prefill_input input{experts,routes,empty,t,32,1,2}; uint64_t candidates = 0;
    const auto counted = count_prefill(input,candidates);
    check(candidates == 1 && counted.ram_candidates == 2 && counted.ssd_candidates == 1 && counted.ssd_limit == 1,
        "prefill candidates: leased RAM entries and drive reads, the reads limited by the staging");
    bool in_place = false; const auto selected = plan_prefill(input,counted,in_place);
    check(selected.ssd_limit == 1 && selected.chosen.empty(), "a plan without placeable items moves nothing");

    // Non-decode-host UMA graph-lane: host_call_us=0, host_expert_us=1e6, vector_tokens=1, in_place_only=true.
    // A 1-token tail pass must keep every expert on the CPU and miss_costs must retain cpu_expert_us.
    lane_measurement uma_no_decode = {0, 0, 0, 1e6, 1, 0, 0, 0, true, true};
    lane_geometry uma_lane = {0, 0, true, true};
    decode_learning uma_dec; uma_dec.cpu_expert_us = 450.0;
    const auto t_tail1 = make_table(cost, prior, uma_dec, prefill, uma_no_decode, uma_lane, 1, 0);
    std::vector<ssd_place_item> tail_items(8);
    for (auto & x : tail_items) { x.routes = 1; x.mb = 6.3; x.movable = true; }
    const auto tail_placed = ssd_place_layer(t_tail1, 1, 8, tail_items.data(), tail_items.size());
    check(tail_placed.moved.empty(), "1-token tail pass on non-decode-host UMA must stay on CPU");
    check(near(miss_costs(1, 450.0, 2000.0, true, uma_no_decode.host_expert_us).ram_us, 450.0),
        "non-decode-host UMA miss_costs must use cpu_expert_us");

    // Non-double-scaling of cpu_one_us: when cpu_alone_us is observed (100 us) and subsequent
    // moved layers raise cpu_expert_us toward cpu_shared_us (200 us), make_table() must keep
    // cpu_one_us anchored to cpu_alone_us (100 us) so cpu_moved (2.0) is applied exactly once.
    {
        decode_learning d;
        observe_expert(d, {100.0, 40.0, true, false});
        for (int i = 0; i < 30; ++i) { observe_expert(d, {200.0, 80.0, true, true}); }
        check(d.cpu_expert_us > 190.0 && near(d.cpu_alone_us, 100.0) && near(d.cpu_shared_us, 200.0),
            "moved observations raise cpu_expert_us while keeping cpu_alone_us uncontaminated");
        const auto td = make_table(cost, prior, d, prefill, measured, lane, 1, 0);
        check(near(td.cpu_one_us, 100.0) && near(td.cpu_moved, 2.0),
            "make_table must use cpu_alone_us for cpu_one_us to avoid double-scaling by cpu_moved");
    }

    // Outlier clamping and stale-layer relaxation for cpu_shared_us / cpu_moved:
    // a single OS preemption spike cannot blow up cpu_expert_us or cpu_moved beyond 3.0.
    {
        decode_learning d;
        observe_expert(d, {100.0, 40.0, true, false});
        observe_expert(d, {50000.0, 20000.0, true, true}); // extreme OS jitter outlier
        check(near(d.cpu_expert_us, 100.0) && d.cpu_shared_us <= 400.0 && d.cpu_moved() <= 3.0,
            "extreme OS jitter outlier must not corrupt cpu_expert_us and cpu_moved must stay <= 3.0");
        const double before_relax = d.cpu_shared_us;
        for (int i = 0; i < 120; ++i) { observe_layer(d, 0, 0, 100.0, 110.0); }
        check(d.cpu_shared_us < before_relax && d.cpu_shared_us > d.cpu_alone_us,
            "stale cpu_shared_us without moved observations must relax smoothly toward cpu_alone_us");
        observe_expert(d, {120.0, 50.0, true, true});
        check(d.shared_stale_layers == 0, "fresh moved observation must reset stale counter");
    }

    // NNLS-clamped host_call_us == 0 with positive host_expert_us must preserve 0 (never inject resident_call_us).
    {
        lane_measurement zero_call = {15.0, 10.0, 0.0, 25.0, 1, 0, 0, 0, true, true};
        const auto tz = make_table(cost, prior, decode, prefill, zero_call, uma_lane, 1, 0);
        check(tz.vector.moved.call_us == 0.0 && tz.vector.moved.expert_us == 25.0,
            "measured host_call_us==0 with host_expert_us>0 must not fall back to resident_call_us");
    }
}

static void calibration_contract() {
    prefill_learning s; s.window = 2; cost_lines prior, cost;
    s.cpu_fit.add(1,100); s.cpu_fit.add(2,200);
    prefill_feedback f = {}; f.gpu.add(1,20); f.gpu.add(2,30); f.ntokens = 32;
    f.read_bytes = 1000000; f.read_us = 100; f.engine_overhead_us = 10; f.output_add_us = 3; f.transient_wait_us = 7;
    auto fit = observe_prefill_lines(s,cost,prior,f);
    check(fit.gpu_lane_us == 57 && fit.gpu_overhead_us == 13 && s.cpu.items.size() == 1 && s.gpu.items.size() == 1 &&
        s.calibrations == 0,
        "event overhead excludes transient waits and defers publication count until overhead fit");
    observe_prefill_overhead(s,cost,fit.overhead,.1);
    check(s.calibrations == 1 && near(cost.gpu_overhead_fixed_us,9.8) && cost.gpu_token_us == .1, "one row count keeps transfer prior and fits fixed part");
    f.ntokens = 64; f.engine_overhead_us = 20; fit = observe_prefill_lines(s,cost,prior,f); observe_prefill_overhead(s,cost,fit.overhead,.1);
    f.ntokens = 128; f.engine_overhead_us = 40; fit = observe_prefill_lines(s,cost,prior,f); observe_prefill_overhead(s,cost,fit.overhead,.1);
    check(s.gpu.items.size() == 2 && s.gpu.next == 1 && s.overhead.items.size() == 2 && fit.overhead.min_tokens == 64 &&
        fit.overhead.max_tokens == 128,
        "calibration expiry is the existing per-pass circular window");
    f.gpu = {}; f.engine_overhead_us = 0; f.upload_us = 4; f.ssd_upload_us = 6; f.total_worker_us = 50; f.read_wait_us = 10;
    fit = observe_prefill_lines(s,cost,prior,f);
    check(fit.gpu_lane_us == 10 && fit.gpu_overhead_us == 0, "CPU-only sample cannot train GPU overhead from worker bookkeeping");

    // Mixed cold+warm graph-lane pass: engine_overhead_us excludes cold batch compute from gpu_overhead_us.
    prefill_learning m; m.window = 4; cost_lines m_cost;
    prefill_feedback mf = {}; mf.ntokens = 4096;
    mf.host.add(100, 15000); mf.host.add(300, 18000);
    mf.total_worker_us = 63000; mf.read_wait_us = 0; mf.engine_overhead_us = 1200; mf.output_add_us = 300;
    const auto mfit = observe_prefill_lines(m, m_cost, prior, mf);
    check(near(mfit.gpu_lane_us, 33000.0) && near(mfit.gpu_overhead_us, 1500.0),
        "explicit engine_overhead_us excludes uncalibrated cold batch compute from gpu_overhead_us");

    // The drive's line follows the newest layer with reads: two layers at 1 GB/s, then one at 10 GB/s and one without
    // reads, price the next layer's reads at 10 GB/s.
    prefill_learning d; d.window = 4; cost_lines none;
    prefill_feedback r = {}; r.ntokens = 32;
    for (const double us : {1e6, 1e6, 1e5, 0.0}) {
        r.read_bytes = us > 0 ? 1000000000 : 0; r.read_us = us; (void) observe_prefill_lines(d,none,prior,r);
    }
    decode_learning idle;
    lane_measurement measured = {2, 3, 4, 5, 1, 100, 200, 7, true};
    lane_geometry lane = {4096, 2048, true, true};
    const auto t = make_table(none, prior, idle, d, measured, lane, 32, 0);
    check(d.reads.us == 1e5 && near(t.drive_us_per_mb, 100) && t.drive_fixed_us == 0,
        "the drive's line follows the newest grouped-prefill layer with reads");
}
// A line learns only from the layers that measured it. A request's last short pass keeps every expert on the CPU,
// layer after layer; counted as samples, its layers pushed the GPU lane's out of the window, and the next layers that
// ran one-route experts on the lane were left to price it alone: the prior's shape scaled to 450 us an expert, about
// 100 us a route, so the next prompt kept its experts on the CPU.
static void lane_window_contract() {
    prefill_learning s; s.window = 4; cost_lines prior, cost;
    prefill_feedback wide = {}; wide.ntokens = 2048;
    for (const double x : {100.0, 300.0, 1000.0, 3000.0}) { wide.host.add(x, 100 + 0.94 * x); }
    for (int i = 0; i < 4; ++i) { s.cpu_fit = {}; s.cpu_fit.add(10, 200); (void) observe_prefill_lines(s, cost, prior, wide); }
    check(std::fabs(cost.gpu_host_route_us - 0.94) < 0.02 && std::fabs(cost.gpu_host_fixed_us - 100) < 20,
        "a wide pass fits the lane's line");
    const double fixed = cost.gpu_host_fixed_us, route = cost.gpu_host_route_us;
    prefill_feedback tail = {}; tail.ntokens = 4;
    for (int i = 0; i < 4; ++i) { s.cpu_fit = {}; s.cpu_fit.add(1, 50); (void) observe_prefill_lines(s, cost, prior, tail); }
    check(cost.gpu_host_fixed_us == fixed && cost.gpu_host_route_us == route && s.gpu_host.items.size() == 4,
        "a pass without lane work leaves the lane's line and samples");
    prefill_feedback one = {}; one.ntokens = 1;
    for (int i = 0; i < 8; ++i) { one.host.add(1, 450); }
    for (int i = 0; i < 8; ++i) { s.cpu_fit = {}; (void) observe_prefill_lines(s, cost, prior, one); }
    check(cost.gpu_host_route_us > 0.5 && cost.gpu_host_route_us < 1.5 &&
        cost.gpu_host_fixed_us + 300 * cost.gpu_host_route_us < 1000,
        "a full window of one-route layers after a wide pass does not evict or poison the lane's slope");

    // Cold-start short prompt (only narrow x=1 resident hits) keeps slope bounded by prior_slope,
    // and immediately switches cleanly once a wide pass arrives.
    prefill_learning cold; cold.window = 4; cost_lines cold_cost;
    prefill_feedback short_res = {}; short_res.ntokens = 4;
    for (int i = 0; i < 8; ++i) { short_res.gpu.add(1.0, 450.0); }
    for (int i = 0; i < 4; ++i) { (void) observe_prefill_lines(cold, cold_cost, prior, short_res); }
    check(near(cold_cost.gpu_route_us, prior.gpu_route_us) && near(cold_cost.gpu_fixed_us, 450.0 - prior.gpu_route_us),
        "cold-start short pass does not scale gpu_route_us up to ~111 us/route");
    prefill_feedback wide_gpu = {}; wide_gpu.ntokens = 2048;
    for (const double x : {100.0, 300.0, 1000.0, 3000.0}) { wide_gpu.gpu.add(x, 100.0 + 0.94 * x); }
    (void) observe_prefill_lines(cold, cold_cost, prior, wide_gpu);
    check(std::fabs(cold_cost.gpu_route_us - 0.94) < 0.02 && std::fabs(cold_cost.gpu_fixed_us - 100.0) < 20.0 &&
        cold.gpu.items.size() == 1,
        "first wide pass replaces cold-start narrow samples immediately");
}

static void homing_margin_contract() {
    constexpr uint64_t MiB = 1ULL << 20;
    constexpr uint64_t GiB = 1ULL << 30;

    // Backend-aware discrete driver margin matches vk_tier (384 MiB) and vram-tier (64 MiB).
    check(discrete_driver_margin_bytes("Vulkan") == 384 * MiB, "Vulkan driver margin must be 384 MiB");
    check(discrete_driver_margin_bytes("CUDA") == 64 * MiB, "CUDA driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("ROCm") == 64 * MiB, "ROCm driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("MUSA") == 64 * MiB, "MUSA driver margin must be 64 MiB");
    check(discrete_driver_margin_bytes("SYCL") == 64 * MiB, "unknown discrete backend defaults to 64 MiB margin");
    check(discrete_driver_margin_bytes("") == 64 * MiB, "empty backend name defaults to 64 MiB margin");

    // Unified memory (UMA): min(128 MiB, total / 16), never clamped up to discrete driver margin.
    check(elastic_full_fit_safety_bytes(true, true, "Vulkan", 24 * GiB) == 128 * MiB, "UMA 24 GiB cap is 128 MiB");
    check(elastic_full_fit_safety_bytes(true, true, "CUDA", 1 * GiB) == 64 * MiB, "UMA 1 GiB scales as total/16");
    check(elastic_full_fit_safety_bytes(true, false, "Metal", 512 * MiB) == 32 * MiB, "UMA 512 MiB scales without clamp");
    check(elastic_full_fit_safety_bytes(true, true, "Metal", 0) == 128 * MiB, "UMA total=0 keeps 128 MiB cap");

    // Discrete Vulkan: min(384 MiB, total / 16), clamped >= min(384 MiB, total) when tier_capable.
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 24 * GiB) == 384 * MiB, "Vulkan 24 GiB full-fit safety is 384 MiB");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 4 * GiB) == 384 * MiB, "Vulkan 4 GiB tier_capable clamps to 384 MiB");
    check(elastic_full_fit_safety_bytes(false, false, "Vulkan", 4 * GiB) == 256 * MiB, "Vulkan 4 GiB non-tier uses total/16");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 256 * MiB) == 256 * MiB, "Vulkan tiny GPU clamps at total");
    check(elastic_full_fit_safety_bytes(false, true, "Vulkan", 0) == 384 * MiB, "Vulkan total=0 keeps 384 MiB cap");

    // Discrete CUDA / ROCm / MUSA: min(256 MiB, total / 16), clamped >= min(64 MiB, total) when tier_capable.
    for (const char * name : { "CUDA", "ROCm", "MUSA" }) {
        check(elastic_full_fit_safety_bytes(false, true, name, 24 * GiB) == 256 * MiB,
            "CUDA-family 24 GiB full-fit safety is 256 MiB");
        check(elastic_full_fit_safety_bytes(false, false, name, 24 * GiB) == 256 * MiB,
            "CUDA-family non-tier 24 GiB full-fit safety is 256 MiB");
        check(elastic_full_fit_safety_bytes(false, true, name, 2 * GiB) == 128 * MiB,
            "CUDA-family 2 GiB uses total/16 (128 MiB)");
        check(elastic_full_fit_safety_bytes(false, true, name, 512 * MiB) == 64 * MiB,
            "CUDA-family 512 MiB tier_capable clamps to 64 MiB");
        check(elastic_full_fit_safety_bytes(false, false, name, 512 * MiB) == 32 * MiB,
            "CUDA-family 512 MiB non-tier uses total/16 (32 MiB)");
        check(elastic_full_fit_safety_bytes(false, true, name, 32 * MiB) == 32 * MiB,
            "CUDA-family tiny GPU clamps at total");
        check(elastic_full_fit_safety_bytes(false, true, name, 0) == 256 * MiB,
            "CUDA-family total=0 keeps 256 MiB cap");
    }

    // Other discrete backends retain 512 MiB cap (clamped >= 64 MiB when tier_capable).
    check(elastic_full_fit_safety_bytes(false, true, "Other", 24 * GiB) == 512 * MiB, "other discrete 24 GiB stays 512 MiB");
    check(elastic_full_fit_safety_bytes(false, false, "Other", 4 * GiB) == 256 * MiB, "other discrete 4 GiB scales as total/16");
    check(elastic_full_fit_safety_bytes(false, true, "Other", 512 * MiB) == 64 * MiB, "other discrete 512 MiB tier_capable clamps to 64 MiB");

    // 24 GiB near-fit check: 20,129 MiB free vs 19,744 MiB total experts leaves 385 MiB free,
    // which passes CUDA full-fit (256 MiB safety) while staying below partial-fit (512 MiB safety).
    const uint64_t total_24g = 24 * GiB;
    const uint64_t unheld = 19744 * MiB;
    const uint64_t free_vram = unheld + 385 * MiB;
    const uint64_t cuda_ff_safety = elastic_full_fit_safety_bytes(false, true, "CUDA", total_24g);
    const uint64_t vk_ff_safety = elastic_full_fit_safety_bytes(false, true, "Vulkan", total_24g);
    const uint64_t partial_safety = 512 * MiB;
    check(free_vram - cuda_ff_safety >= unheld, "24 GiB CUDA full-fit admits case with 385 MiB free remaining");
    check(free_vram - vk_ff_safety >= unheld, "24 GiB Vulkan full-fit admits case with 385 MiB free (>= 384 MiB)");
    check(free_vram - partial_safety < unheld, "partial-fit 512 MiB safety remains stricter than 385 MiB");
}

static void cost_filter_contract() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Physical edge cases: non-positive / non-finite ignored before and after seeding without consuming cold-start state.
    {
        cost_filter f;
        for (const double bad : {0.0, -1.0, -1e9, nan, inf, -inf}) {
            check(f.observe(bad) == 0.0 && f.seen == 0, "invalid sample before seeding must be ignored");
        }
        // Single-sample immediate-read contract preserved.
        check(f.observe(250.0) == 250.0, "first valid sample must be visible immediately");
        for (const double bad : {0.0, -5.0, nan, inf, -inf}) {
            check(f.observe(bad) == 250.0, "invalid sample after seeding must leave estimate unchanged");
        }
        // Even-window median must not overflow on extreme finite doubles.
        cost_filter big;
        const double huge = 1e308;
        big.observe(1.0);
        for (int i = 0; i < 4; ++i) { big.observe(huge); }
        check(std::isfinite(big.value) && near(big.value, huge), "even-window median must not overflow finite doubles");
    }

    // Cold-start single spike (9631.0 / 18739.4, ratio 1.95x) followed by normal samples (110.9 / 1664.2):
    // median-of-3 cold-start recovery drops immediately to steady-state (~15x ratio) on the 3rd valid sample.
    {
        cost_filter ram, drive;
        ram.observe(0.0); drive.observe(nan); // must not disturb cold-start seen count
        check(near(ram.observe(9631.0), 9631.0) && near(drive.observe(18739.4), 18739.4),
            "single cold-start sample remains immediately readable");
        ram.observe(110.9); drive.observe(1664.2);
        ram.observe(112.0); drive.observe(1660.0);
        check(near(ram.value, 112.0) && near(drive.value, 1664.2) && drive.value / ram.value > 14.5,
            "cold-start spike must recover via median-of-3 on 3rd sample");

        // Median-of-3 also rejects a low glitch paired with a high cold-start spike.
        cost_filter both;
        both.observe(9631.0);
        both.observe(1.0);
        both.observe(110.9);
        check(near(both.value, 110.9), "cold-start median-of-3 must reject both high spike and low glitch");

        // Cold-start multi-layer burst (5 stalled layers) recovers on the 3rd normal layer.
        cost_filter ram_burst, drive_burst;
        for (int i = 0; i < 5; ++i) { ram_burst.observe(9631.0); drive_burst.observe(18739.4); }
        for (int i = 0; i < 3; ++i) { ram_burst.observe(110.9); drive_burst.observe(1664.2); }
        check(near(ram_burst.value, 110.9) && near(drive_burst.value, 1664.2) &&
              std::fabs(drive_burst.value / ram_burst.value - 1664.2 / 110.9) < 1e-9,
            "multi-layer cold-start burst must snap cleanly to steady state after 3 normal layers");

        // Mirrors test-ssd-vram-elastic: 5x drive spike on layer 1 + 39 normal layers, constant RAM.
        cost_filter elastic_ram, elastic_drv;
        for (int l = 1; l <= 40; ++l) {
            elastic_ram.observe(400.0);
            elastic_drv.observe(l == 1 ? 10000.0 : 2000.0);
        }
        check(std::fabs(elastic_ram.value - 400.0) < 1e-12 && std::fabs(elastic_drv.value - 2000.0) < 1e-12,
            "5x layer-1 drive spike and constant RAM stream must stay exact");
    }

    // Mid-run transient outlier spikes (100x upward for 1..3 layers, 100x downward for 1..2 layers) are rejected,
    // and cold-start shortcut never adopts early upward spikes.
    {
        cost_filter early_up;
        early_up.observe(110.9);
        early_up.observe(9631.0);
        early_up.observe(9500.0);
        check(near(early_up.value, 110.9), "early 2-sample upward spike must not trigger cold-start shortcut");
        early_up.observe(110.9);
        check(near(early_up.value, 110.9), "normal sample after early upward spike resets outlier run");

        cost_filter f;
        for (int i = 0; i < 10; ++i) { f.observe(110.9); }
        for (int k = 0; k < 3; ++k) {
            check(near(f.observe(11090.0), 110.9), "1..3 transient 100x upward spikes must be rejected");
        }
        check(near(f.observe(110.9), 110.9), "in-band sample resets pending upward outlier run");
        check(near(f.observe(11090.0), 110.9), "later isolated 100x spike after reset must still be rejected");
        check(near(f.observe(1.0), 110.9) && near(f.observe(1.0), 110.9),
            "1..2 transient downward glitches must be rejected");
        check(near(f.observe(110.9), 110.9), "in-band sample restores normal tracking after downward glitch");
    }

    // Genuine sustained regime shifts converge cleanly in both directions without spike contamination.
    {
        cost_filter up;
        for (int i = 0; i < 10; ++i) { up.observe(110.0); }
        for (int i = 0; i < 3; ++i) { check(near(up.observe(500.0), 110.0), "upward shift waits for 4 samples"); }
        check(near(up.observe(50000.0), 500.0), "4-sample upward re-anchor uses median and ignores embedded spike");
        for (int i = 0; i < 5; ++i) { up.observe(500.0); }
        check(near(up.value, 500.0), "sustained upward regime shift settles at 500");

        // Invalid samples mid-shift do not reset the pending shift run.
        cost_filter down;
        down.observe(500.0);
        down.observe(110.0);
        down.observe(nan);
        down.observe(0.0);
        down.observe(110.0);
        check(near(down.value, 110.0), "invalid samples must not break cold-start recovery");

        cost_filter down_mid;
        for (int i = 0; i < 10; ++i) { down_mid.observe(500.0); }
        down_mid.observe(110.0);
        down_mid.observe(-3.0);
        down_mid.observe(110.0);
        check(near(down_mid.value, 500.0), "mid-run downward shift waits for 3 samples");
        check(near(down_mid.observe(110.0), 110.0), "mid-run sustained downward shift snaps to 110 on 3rd sample");
    }

    // End-to-end decode_learning + miss_costs + admission filters (cold-start stall, SSD-only tail after single RAM hit,
    // full top-8 mid-run stalled batch, genuine upward shift, and manual cpu_expert_us override).
    {
        decode_learning d;
        cost_filter ram, drive;
        bool seen_ram = false;
        auto run_layer = [&](double cpu_us, int experts, bool has_ram, size_t ssd, double ssd_us_per_expert) {
            for (int e = 0; e < experts; ++e) {
                observe_expert(d, {cpu_us, 0.4 * cpu_us, ssd == 0, false});
            }
            const auto c = miss_costs(ssd, d.cpu_expert_us, double(ssd) * ssd_us_per_expert, false, 0.0);
            if (has_ram && c.ram_us > 0.0) { seen_ram = true; }
            if (has_ram || seen_ram) { ram.observe(c.ram_us); }
            if (ssd > 0) { drive.observe(c.drive_us); }
        };
        // L0 stalls all 8 experts with a single RAM hit; L1..L39 are normal SSD-only layers.
        run_layer(9631.0, 8, true, 7, 18739.4);
        check(near(ram.value, 9631.0) && near(drive.value, 18739.4), "L0 seeds initial cold-start values");
        for (int l = 1; l < 40; ++l) {
            run_layer(110.9, 8, false, 8, 1664.2);
        }
        check(near(d.cpu_expert_us, 110.9) && near(ram.value, 110.9) && near(drive.value, 1664.2) &&
              drive.value / ram.value > 14.9,
            "cold-start L0 stall followed by SSD-only normal layers must converge to ~110.9 / ~1664.2 (~15x)");

        // Single mid-run stalled top-8 layer (8 identical outliers) must not contaminate cpu_expert_us or tier filters.
        run_layer(9631.0, 8, true, 4, 18739.4);
        check(near(d.cpu_expert_us, 110.9) && near(d.cpu_alone_us, 0.0) &&
              near(ram.value, 110.9) && near(drive.value, 1664.2),
            "full top-8 mid-run stalled layer must not corrupt cpu_expert_us or admission costs");

        // Sustained genuine CPU slowdown (110.9 -> 500.0) across multiple layers still converges cleanly.
        for (int l = 0; l < 8; ++l) {
            run_layer(500.0, 4, true, 4, 8000.0);
        }
        check(near(d.cpu_expert_us, 500.0) && near(ram.value, 500.0) && near(drive.value, 8000.0),
            "sustained CPU and drive shift across layers must converge to new steady state");

        // Manual override of cpu_expert_us resyncs cpu_expert_filter cleanly.
        decode_learning manual;
        manual.cpu_expert_us = 450.0;
        observe_expert(manual, {500.0, 200.0, true, false});
        check(near(manual.cpu_expert_us, 455.0), "manual cpu_expert_us assignment must resync filter");
        // Non-finite/non-positive expert_us leaves decode_learning untouched.
        observe_expert(manual, {nan, nan, true, false});
        observe_expert(manual, {0.0, 0.0, true, false});
        check(near(manual.cpu_expert_us, 455.0) && near(manual.cpu_alone_us, 500.0),
            "invalid expert_us must not corrupt decode_learning");
    }
}

static void drop_contract() {
    const int32_t ids[6] = { 5, 1, 7, -1, 6, 3 };
    const float weights[6] = { .4f, .3f, .1f, .9f, .1f, .1f };
    const uint8_t none[6] = {}, held[6] = { 0, 0, 1, 0, 0, 1 };
    std::vector<uint8_t> drop;
    check(plan_expert_drop(ids, weights, none, 6, 0.0, drop) == 1.0 && drop == std::vector<uint8_t>(6, 0), "no budget drops nothing");
    const double scale = plan_expert_drop(ids, weights, none, 6, 0.21, drop);
    check(drop == std::vector<uint8_t>({ 0, 0, 1, 0, 1, 0 }), "the lowest weights go first, within the budget, a skipped slot not counted");
    const double total = double(.4f) + double(.3f) + 3 * double(.1f);
    check(near(scale, total / (total - 2 * double(.1f))), "the kept weights scale back to the total");
    plan_expert_drop(ids, weights, held, 6, 0.5, drop);
    check(drop == std::vector<uint8_t>({ 0, 0, 0, 0, 1, 0 }) || drop == std::vector<uint8_t>({ 0, 1, 0, 0, 1, 0 }), "a held expert never goes");
    check(!drop[0], "the strongest pick stays while half must");
    plan_expert_drop(ids, weights, none, 6, 0.5, drop);
    check(std::count(drop.begin(), drop.end(), 1) == 2, "at least half of the five live picks stay (three)");
}
int main() {
    learning_contract(); prefetch_contract(); placement_contract(); calibration_contract(); lane_window_contract();
    homing_margin_contract(); cost_filter_contract(); drop_contract();
    std::puts("RUNTIME_POLICY_PASS learning placement prefetch calibration homing_margin cost_filter drop");
}
