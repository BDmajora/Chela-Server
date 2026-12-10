// SPDX-License-Identifier: Apache-2.0
#ifndef LLAMA_ATTN_SPILL_COSTS_H
#define LLAMA_ATTN_SPILL_COSTS_H

#include <cstddef>
#include <cstdint>

// Optional runtime override for pinned (zero-copy DMA) host-spilled KV layers.
// Unpinned/pageable layers (Tier-3 cached mmap or unregistered Tier-2) ignore this field.
enum llm_spilled_kv_route_override : uint8_t {
    LLM_SPILLED_KV_ROUTE_AUTO      = 0,
    LLM_SPILLED_KV_ROUTE_FORCE_GPU = 1,
    LLM_SPILLED_KV_ROUTE_FORCE_CPU = 2,
};

// Measured bandwidth/latency terms from place.costs used to gate CPU-native
// 1-token decode FlashAttention over host-spilled KV buffers.
// Zero (or non-finite) means unmeasured.
struct llm_spilled_kv_cpu_decode_costs {
    double  link_gbps       = 0.0; // measured pinned H2D link GB/s
    double  pageable_gbps   = 0.0; // measured pageable H2D GB/s
    double  dram_gbps       = 0.0; // measured host DRAM read GB/s
    double  cpu_fixed_us    = 0.0; // optional measured CPU call fixed cost in us
    uint8_t pinned_override = LLM_SPILLED_KV_ROUTE_AUTO;

    bool operator==(const llm_spilled_kv_cpu_decode_costs & other) const noexcept {
        return link_gbps       == other.link_gbps &&
               pageable_gbps   == other.pageable_gbps &&
               dram_gbps       == other.dram_gbps &&
               cpu_fixed_us    == other.cpu_fixed_us &&
               pinned_override == other.pinned_override;
    }

    bool operator!=(const llm_spilled_kv_cpu_decode_costs & other) const noexcept {
        return !(*this == other);
    }
};

// Lightweight 2-arm 1-token decode self-tuner for pinned (zero-copy DMA) host-spilled KV layers.
// Static serialized bandwidth formulas miss async kv_stream copy overlap and GPU boost-clock droop
// on discrete GPUs (especially hybrid DeltaNet/attention models). Unpinned/pageable layers
// (Tier-3 cached mmap, unregistered Tier-2) are excluded because copy_bounce amplifies DRAM traffic.
struct llm_spilled_kv_pinned_tuner {
    static constexpr int     k_warmup_base              = 3;
    static constexpr int     k_warmup_alt               = 3;
    static constexpr int     k_samples                  = 7;
    // Exact one-sided Mann-Whitney U critical values for alpha = 0.10 (scaled by 2 for half-ties):
    //   - 7 vs 7: U <= 13 (u2 <= 26) is the largest integer with p < 0.10
    //             (p = 283 / C(14,7) = 283/3432 = 8.25%; U = 14 is 10.43%).
    //             Compared to 5-vs-5 (U <= 4, 39.9% power at d = 1.0 sigma), 7-vs-7 lifts
    //             detection power under noisy page-cache decode jitter to 63.4% at d = 1.0 sigma
    //             and 75.0% at d = 1.2 sigma, keeps harmful switch rate <= 0.1% at d = -1.0 sigma,
    //             tolerates an extreme spike above all 7 baseline samples (U = 7 <= 13), and keeps
    //             the two-window monitor false-positive rate at (283/3432)^2 = 0.68%.
    //   - 2 vs 7 (after early_abort): U <= 1 (u2 <= 2) is the largest integer with p < 0.10
    //             (p = 2 / C(9,2) = 2/36 = 5.56%; U = 2 is 11.11%).
    static constexpr int     k_mw_u2_max                = 26;
    static constexpr int     k_mw_early_u2_max          = 2;
    static constexpr int64_t k_early_abort_pct          = 140;               // abort alt after 2 steps if both >= 1.40x base
    static constexpr int     k_monitor_stride           = 16;                // idle steps between post-decision monitor checks
    static constexpr int64_t k_reprobe_min_cooldown_us  = 10LL * 1000 * 1000; // 10s initial cooldown (laptop turbo window)
    static constexpr int64_t k_reprobe_max_cooldown_us  = 60LL * 1000 * 1000; // 60s max backoff on confirmed same winner
    static constexpr int64_t k_max_valid_step_us        = 5000000;           // ignore extreme >5s external stalls
    static constexpr int     k_max_skipped_steps        = 8;

    enum class phase : uint8_t {
        idle = 0,
        base_warmup,
        base_sample,
        alt_warmup,
        alt_sample,
        decided,
    };

    struct step_event {
        bool    override_changed = false;
        bool    decided          = false;
        bool    early_abort      = false;
        bool    reprobe_started  = false;
        bool    reprobe          = false;
        bool    base_is_cpu      = true;
        bool    winner_is_cpu    = true;
        int     pinned_layers    = 0;
        size_t  active_bytes     = 0;
        int64_t base_med_us      = 0;
        int64_t alt_med_us       = 0;
        int     mw_u2            = -1; // 2 * U when Mann-Whitney U was evaluated, -1 otherwise
    };

    phase   state                = phase::idle;
    uint8_t cur_override         = LLM_SPILLED_KV_ROUTE_AUTO;
    bool    auto_is_cpu          = true;
    bool    base_is_cpu          = true;
    bool    winner_is_cpu        = true;
    bool    reprobing            = false;
    bool    can_reprobe          = false;
    bool    mon_active           = false;
    int     key_layers           = 0;
    size_t  key_bytes            = 0;
    int     warmup_left          = 0;
    int     n_base               = 0;
    int     n_alt                = 0;
    int     n_loser              = 0;
    int     n_mon                = 0;
    int     mon_stride_left      = 0;
    int     n_skipped            = 0;
    int64_t base_us[k_samples]   = {};
    int64_t alt_us[k_samples]    = {};
    int64_t loser_us[k_samples]  = {};
    int64_t mon_us[k_samples]    = {};
    int64_t base_med_us          = 0;
    int64_t alt_med_us           = 0;
    int64_t loser_med_us         = 0;
    int64_t reprobe_backoff_us   = k_reprobe_min_cooldown_us;
    int64_t reprobe_after_us     = 0;

    uint8_t active_override() const noexcept {
        return cur_override;
    }

    uint8_t override_for_cpu(bool want_cpu) const noexcept {
        if (want_cpu == auto_is_cpu) {
            return LLM_SPILLED_KV_ROUTE_AUTO;
        }
        return want_cpu ? LLM_SPILLED_KV_ROUTE_FORCE_CPU : LLM_SPILLED_KV_ROUTE_FORCE_GPU;
    }

    bool in_alt_arm() const noexcept {
        return state == phase::alt_warmup || state == phase::alt_sample;
    }

    bool is_decided() const noexcept {
        return state == phase::decided;
    }

    // Returns true only when prepare_step() needs a monotonic timestamp to evaluate monitor cooldown.
    bool needs_timestamp() const noexcept {
        return state == phase::decided && can_reprobe && !mon_active && mon_stride_left == 0;
    }

    // Discard any partial monitor or pre-flip re-probe confirmation window (e.g. across prefill)
    // and skip k_warmup_base decode tokens before sampling again.
    void reset_monitor_window() noexcept {
        if (state == phase::decided) {
            mon_active      = false;
            n_mon           = 0;
            mon_stride_left = k_warmup_base;
        } else if (reprobing && state == phase::base_sample) {
            reprobing       = false;
            n_base          = 0;
            mon_active      = false;
            n_mon           = 0;
            mon_stride_left = k_warmup_base;
            state           = phase::decided;
        }
    }

    // Reset all state back to AUTO (returns true if active override changed).
    bool invalidate() noexcept {
        const bool changed = (cur_override != LLM_SPILLED_KV_ROUTE_AUTO);
        state              = phase::idle;
        cur_override       = LLM_SPILLED_KV_ROUTE_AUTO;
        auto_is_cpu        = true;
        base_is_cpu        = true;
        winner_is_cpu      = true;
        reprobing          = false;
        can_reprobe        = false;
        mon_active         = false;
        key_layers         = 0;
        key_bytes          = 0;
        warmup_left        = 0;
        n_base             = 0;
        n_alt              = 0;
        n_loser            = 0;
        n_mon              = 0;
        mon_stride_left    = 0;
        n_skipped          = 0;
        base_med_us        = 0;
        alt_med_us         = 0;
        loser_med_us       = 0;
        reprobe_backoff_us = k_reprobe_min_cooldown_us;
        reprobe_after_us   = 0;
        return changed;
    }

    // Abort only an in-progress probe (preserve an already-decided winner across between-request
    // layer resets; prepare_step() still re-probes if pinned_layers or active_bytes shifts 2x).
    bool invalidate_if_probing() noexcept {
        if (state == phase::idle) {
            return false;
        }
        if (state == phase::decided || (reprobing && state == phase::base_sample)) {
            reset_monitor_window();
            return false;
        }
        return invalidate();
    }

    // Abort an in-progress alt probe (e.g. if allocating the alt graph failed or spilled VRAM)
    // and permanently lock the baseline arm for the current (pinned_layers, active_bytes) shape.
    bool abort_alt_to_base() noexcept {
        const uint8_t base_ov = (key_layers > 0 && key_bytes > 0)
            ? override_for_cpu(base_is_cpu)
            : uint8_t(LLM_SPILLED_KV_ROUTE_AUTO);
        const bool changed = (cur_override != base_ov);
        cur_override       = base_ov;
        winner_is_cpu      = base_is_cpu;
        reprobing          = false;
        can_reprobe        = false;
        mon_active         = false;
        n_mon              = 0;
        mon_stride_left    = 0;
        state              = (key_layers > 0 && key_bytes > 0) ? phase::decided : phase::idle;
        warmup_left        = 0;
        n_alt              = 0;
        return changed;
    }

    static bool bytes_shifted(size_t prev, size_t cur) noexcept {
        if (prev == 0 || cur == 0) {
            return prev != cur;
        }
        return (cur >= prev * 2) || (prev >= cur * 2);
    }

    static int64_t median_of(const int64_t * vals, int n) noexcept {
        int64_t tmp[k_samples] = {};
        for (int i = 0; i < n; ++i) {
            tmp[i] = vals[i];
            for (int j = i; j > 0 && tmp[j] < tmp[j - 1]; --j) {
                const int64_t t = tmp[j];
                tmp[j] = tmp[j - 1];
                tmp[j - 1] = t;
            }
        }
        return n > 0 ? tmp[n / 2] : 0;
    }

    // Returns 2 * U where U counts pairs (i, j) with a[i] > b[j] (ties count 0.5 -> +1).
    // Small values indicate `a` is stochastically smaller (faster) than `b`.
    static int mann_whitney_u2(const int64_t * a, int na, const int64_t * b, int nb) noexcept {
        int u2 = 0;
        for (int i = 0; i < na; ++i) {
            for (int j = 0; j < nb; ++j) {
                if (a[i] > b[j]) {
                    u2 += 2;
                } else if (a[i] == b[j]) {
                    u2 += 1;
                }
            }
        }
        return u2;
    }

    // True when `samples[0..k_samples-1]` (current winner) has become statistically slower
    // than the previously measured `loser_us[0..n_loser-1]` at exact one-sided alpha = 0.10.
    bool is_inverted(const int64_t * samples, int64_t med_us, int * out_u2 = nullptr) const noexcept {
        if (out_u2) {
            *out_u2 = -1;
        }
        if (loser_med_us <= 0 || med_us <= loser_med_us) {
            return false;
        }
        if (n_loser == k_samples) {
            const int u2 = mann_whitney_u2(loser_us, k_samples, samples, k_samples);
            if (out_u2) {
                *out_u2 = u2;
            }
            return u2 <= k_mw_u2_max;
        }
        if (n_loser == 2) {
            const int u2 = mann_whitney_u2(loser_us, 2, samples, k_samples);
            if (out_u2) {
                *out_u2 = u2;
            }
            return u2 <= k_mw_early_u2_max;
        }
        return false;
    }

    void finish_decision(bool alt_wins, bool early_abort, int u2, int64_t now_us, step_event & ev) noexcept {
        const bool    was_reprobe        = reprobing;
        const bool    next_winner_is_cpu = alt_wins ? !base_is_cpu : base_is_cpu;
        const uint8_t next_ov            = override_for_cpu(next_winner_is_cpu);

        ev.override_changed = (next_ov != cur_override);
        cur_override        = next_ov;
        winner_is_cpu       = next_winner_is_cpu;

        if (alt_wins) {
            for (int i = 0; i < k_samples; ++i) {
                loser_us[i] = base_us[i];
            }
            n_loser      = k_samples;
            loser_med_us = base_med_us;
        } else if (early_abort) {
            loser_us[0]  = alt_us[0];
            loser_us[1]  = alt_us[1];
            n_loser      = 2;
            loser_med_us = alt_med_us;
        } else {
            for (int i = 0; i < k_samples; ++i) {
                loser_us[i] = alt_us[i];
            }
            n_loser      = k_samples;
            loser_med_us = alt_med_us;
        }

        if (was_reprobe && !alt_wins) {
            reprobe_backoff_us = (reprobe_backoff_us <= k_reprobe_max_cooldown_us / 2)
                ? (reprobe_backoff_us * 2)
                : k_reprobe_max_cooldown_us;
        } else {
            reprobe_backoff_us = k_reprobe_min_cooldown_us;
        }

        can_reprobe      = (loser_med_us > 0);
        reprobe_after_us = (now_us > 0) ? (now_us + reprobe_backoff_us) : 0;
        mon_active       = false;
        n_mon            = 0;
        mon_stride_left  = k_monitor_stride;
        reprobing        = false;
        state            = phase::decided;

        ev.decided       = true;
        ev.early_abort   = early_abort;
        ev.reprobe       = was_reprobe;
        ev.winner_is_cpu = winner_is_cpu;
        ev.base_med_us   = base_med_us;
        ev.alt_med_us    = alt_med_us;
        ev.mw_u2         = u2;
    }

    // Inspect the upcoming 1-token decode graph. Returns true when this step should be timed.
    // Sets *out_override_changed if a shape shift reset an active non-AUTO override back to AUTO.
    // Callers only need to pass a positive `now_us` when `needs_timestamp()` is true.
    bool prepare_step(int pinned_layers, size_t active_bytes, bool step_pinned_on_cpu,
                      bool * out_override_changed = nullptr, int64_t now_us = 0) noexcept {
        if (out_override_changed) {
            *out_override_changed = false;
        }
        if (pinned_layers <= 0 || active_bytes == 0) {
            return false;
        }
        if (state != phase::idle &&
                (pinned_layers != key_layers || bytes_shifted(key_bytes, active_bytes))) {
            const bool changed = invalidate();
            if (out_override_changed) {
                *out_override_changed = changed;
            }
            if (changed) {
                // Current graph was still built with the previous override; wait for the next
                // step (built with AUTO) before capturing baseline samples.
                return false;
            }
        }
        if (state == phase::decided) {
            if (!can_reprobe) {
                return false;
            }
            if (mon_active) {
                return true;
            }
            if (mon_stride_left > 0) {
                --mon_stride_left;
                return false;
            }
            if (now_us > 0) {
                if (now_us >= reprobe_after_us) {
                    mon_active = true;
                    n_mon      = 0;
                    return true;
                }
                mon_stride_left = k_monitor_stride;
            }
            return false;
        }
        if (state == phase::idle) {
            key_layers         = pinned_layers;
            key_bytes          = active_bytes;
            auto_is_cpu        = step_pinned_on_cpu;
            base_is_cpu        = step_pinned_on_cpu;
            winner_is_cpu      = step_pinned_on_cpu;
            cur_override       = LLM_SPILLED_KV_ROUTE_AUTO;
            reprobing          = false;
            can_reprobe        = false;
            mon_active         = false;
            warmup_left        = k_warmup_base;
            n_base             = 0;
            n_alt              = 0;
            n_loser            = 0;
            n_mon              = 0;
            mon_stride_left    = 0;
            n_skipped          = 0;
            base_med_us        = 0;
            alt_med_us         = 0;
            loser_med_us       = 0;
            reprobe_backoff_us = k_reprobe_min_cooldown_us;
            reprobe_after_us   = 0;
            state              = phase::base_warmup;
            return true;
        }
        if (in_alt_arm() && step_pinned_on_cpu == base_is_cpu) {
            // Alt override did not move pinned layers (e.g. backend cannot run the op); lock baseline.
            const bool changed = abort_alt_to_base();
            if (out_override_changed) {
                *out_override_changed = changed;
            }
            return false;
        }
        return true;
    }

    step_event record_sample(int64_t step_us, int64_t now_us = 0) noexcept {
        step_event ev{};
        ev.base_is_cpu   = base_is_cpu;
        ev.winner_is_cpu = (state == phase::decided) ? winner_is_cpu : base_is_cpu;
        ev.pinned_layers = key_layers;
        ev.active_bytes  = key_bytes;

        if (state == phase::idle) {
            return ev;
        }
        if (state == phase::decided) {
            if (!mon_active) {
                return ev;
            }
            if (step_us <= 0 || step_us > k_max_valid_step_us) {
                mon_active      = false;
                n_mon           = 0;
                mon_stride_left = k_monitor_stride;
                return ev;
            }
            mon_us[n_mon++] = step_us;
            if (n_mon >= k_samples) {
                mon_active      = false;
                n_mon           = 0;
                mon_stride_left = k_monitor_stride;
                const int64_t mon_med_us = median_of(mon_us, k_samples);
                if (is_inverted(mon_us, mon_med_us)) {
                    // Collect a second, fresh confirmation window on the active winner before
                    // flipping arms so transient blips cause zero flips and base_us is unbiased.
                    state       = phase::base_sample;
                    reprobing   = true;
                    base_is_cpu = winner_is_cpu;
                    n_base      = 0;
                    n_alt       = 0;
                    n_skipped   = 0;
                    base_med_us = 0;
                    alt_med_us  = 0;
                }
            }
            return ev;
        }
        if (step_us <= 0 || step_us > k_max_valid_step_us) {
            if (++n_skipped > k_max_skipped_steps) {
                const bool was_reprobe = reprobing;
                ev.override_changed = abort_alt_to_base();
                ev.decided          = true;
                ev.early_abort      = true;
                ev.reprobe          = was_reprobe;
            }
            return ev;
        }

        switch (state) {
            case phase::base_warmup:
                if (--warmup_left <= 0) {
                    state = phase::base_sample;
                }
                break;
            case phase::base_sample:
                base_us[n_base++] = step_us;
                if (n_base >= k_samples) {
                    base_med_us = median_of(base_us, k_samples);
                    if (base_med_us <= 0) {
                        reprobing   = false;
                        can_reprobe = false;
                        state       = phase::decided;
                        break;
                    }
                    if (reprobing) {
                        int inv_u2 = -1;
                        if (!is_inverted(base_us, base_med_us, &inv_u2)) {
                            // First window was a transient spike; keep decided winner without flipping.
                            reprobing       = false;
                            mon_active      = false;
                            n_mon           = 0;
                            mon_stride_left = k_monitor_stride;
                            if (now_us > 0) {
                                reprobe_after_us = now_us + reprobe_backoff_us;
                            }
                            state = phase::decided;
                            break;
                        }
                        ev.reprobe_started = true;
                        ev.reprobe         = true;
                        ev.mw_u2           = inv_u2;
                        ev.base_med_us     = base_med_us;
                        ev.alt_med_us      = loser_med_us;
                    }
                    const uint8_t next_ov = override_for_cpu(!base_is_cpu);
                    ev.override_changed   = (next_ov != cur_override);
                    cur_override          = next_ov;
                    warmup_left           = k_warmup_alt;
                    n_alt                 = 0;
                    state                 = phase::alt_warmup;
                }
                break;
            case phase::alt_warmup:
                if (--warmup_left <= 0) {
                    state = phase::alt_sample;
                }
                break;
            case phase::alt_sample:
                alt_us[n_alt++] = step_us;
                if (n_alt == 2 &&
                        alt_us[0] * 100 >= base_med_us * k_early_abort_pct &&
                        alt_us[1] * 100 >= base_med_us * k_early_abort_pct) {
                    alt_med_us = (alt_us[0] + alt_us[1]) / 2;
                    finish_decision(/*alt_wins=*/false, /*early_abort=*/true, /*u2=*/-1, now_us, ev);
                    break;
                }
                if (n_alt >= k_samples) {
                    alt_med_us   = median_of(alt_us, k_samples);
                    const int u2 = mann_whitney_u2(alt_us, k_samples, base_us, k_samples);
                    const bool alt_wins = (alt_med_us > 0) &&
                        (alt_med_us < base_med_us) &&
                        (u2 <= k_mw_u2_max);
                    finish_decision(alt_wins, /*early_abort=*/false, u2, now_us, ev);
                }
                break;
            case phase::idle:
            case phase::decided:
                break;
        }
        return ev;
    }
};

#endif // LLAMA_ATTN_SPILL_COSTS_H

#if !defined(LLAMA_ATTN_SPILL_TYPES_ONLY) && !defined(LLAMA_ATTN_SPILL_H)
#define LLAMA_ATTN_SPILL_H

#include "ggml.h"
#include "ggml-attn-sparse.h"
#include "ggml-backend.h"
#include "ggml-ssd/gpu/shared-memory.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

static constexpr size_t LLAMA_SPILLED_KV_ALIGN = 256;

struct llm_spilled_kv_layout {
    int64_t capacity;
    size_t  k_nb1;
    size_t  k_nb2;
    size_t  v_nb1;
    size_t  v_nb2;
    size_t  k_bytes;
    size_t  v_bytes;
    size_t  mask_bytes;
    size_t  v_offset;
    size_t  mask_offset;
    size_t  total_bytes;
};

static inline bool llm_spilled_kv_type_supported(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static inline bool llm_spilled_kv_compute_layout(
        const ggml_tensor * k, const ggml_tensor * v, int64_t capacity, llm_spilled_kv_layout & out) {
    if (!k || !v || capacity <= 0 || k->ne[0] <= 0 || k->ne[1] <= 0 || v->ne[0] <= 0 || v->ne[1] <= 0) {
        return false;
    }
    if (k->ne[0] % ggml_blck_size(k->type) != 0 || v->ne[0] % ggml_blck_size(v->type) != 0) {
        return false;
    }
    const size_t cap = static_cast<size_t>(capacity);
    const size_t k_nb1 = ggml_row_size(k->type, k->ne[0]);
    const size_t v_nb1 = ggml_row_size(v->type, v->ne[0]);
    const size_t k_heads = static_cast<size_t>(k->ne[1]);
    const size_t v_heads = static_cast<size_t>(v->ne[1]);
    if (k_nb1 == 0 || v_nb1 == 0 || k_nb1 > SIZE_MAX / k_heads || v_nb1 > SIZE_MAX / v_heads) {
        return false;
    }
    const size_t k_nb2 = k_nb1 * k_heads;
    const size_t v_nb2 = v_nb1 * v_heads;
    if (cap > SIZE_MAX / k_nb2 || cap > SIZE_MAX / v_nb2 || cap > SIZE_MAX / sizeof(ggml_fp16_t)) {
        return false;
    }
    const size_t k_bytes = cap * k_nb2;
    const size_t v_bytes = cap * v_nb2;
    const size_t mask_bytes = cap * sizeof(ggml_fp16_t);
    if (k_bytes > SIZE_MAX - LLAMA_SPILLED_KV_ALIGN) {
        return false;
    }
    const size_t v_offset = GGML_PAD(k_bytes, LLAMA_SPILLED_KV_ALIGN);
    if (v_bytes > SIZE_MAX - v_offset || v_offset + v_bytes > SIZE_MAX - LLAMA_SPILLED_KV_ALIGN) {
        return false;
    }
    const size_t mask_offset = GGML_PAD(v_offset + v_bytes, LLAMA_SPILLED_KV_ALIGN);
    if (mask_bytes > SIZE_MAX - mask_offset) {
        return false;
    }
    const size_t total_bytes = mask_offset + mask_bytes;
    if (total_bytes > static_cast<size_t>(INT64_MAX)) {
        return false;
    }
    out = { capacity, k_nb1, k_nb2, v_nb1, v_nb2, k_bytes, v_bytes, mask_bytes, v_offset, mask_offset, total_bytes };
    return true;
}

static inline ggml_tensor * llm_view_3d_from_bytes(
        ggml_context * ctx0, ggml_tensor * bytes, ggml_type type,
        int64_t ne0, int64_t ne1, int64_t ne2,
        size_t nb1, size_t nb2, size_t offset) {
    const size_t nbytes = static_cast<size_t>(ne2) * nb2;
    ggml_tensor * view = ggml_view_1d(ctx0, bytes, static_cast<int64_t>(nbytes), offset);
    view->type  = type;
    view->ne[0] = ne0;
    view->ne[1] = ne1;
    view->ne[2] = ne2;
    view->ne[3] = 1;
    view->nb[0] = ggml_type_size(type);
    view->nb[1] = nb1;
    view->nb[2] = nb2;
    view->nb[3] = nbytes;
    return view;
}

static inline ggml_tensor * llm_view_1d_from_bytes(
        ggml_context * ctx0, ggml_tensor * bytes, ggml_type type,
        int64_t ne0, size_t offset) {
    const size_t nbytes = ggml_row_size(type, ne0);
    ggml_tensor * view = ggml_view_1d(ctx0, bytes, static_cast<int64_t>(nbytes), offset);
    view->type  = type;
    view->ne[0] = ne0;
    view->ne[1] = 1;
    view->ne[2] = 1;
    view->ne[3] = 1;
    view->nb[0] = ggml_type_size(type);
    view->nb[1] = nbytes;
    view->nb[2] = nbytes;
    view->nb[3] = nbytes;
    return view;
}

// Pack the visible rows in physical cell order, retaining their original mask values.
// Lay out K, V and compact F16 mask consecutively in an aligned byte buffer so each typed view
// can be staged independently across all FlashAttention-supported KV types and threads.
static inline void llm_pack_spilled_kv(ggml_tensor * dst, int ith, int nth, void * userdata) {
    if (nth <= 0 || ith < 0 || ith >= nth) {
        return;
    }
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const ggml_tensor * sel = dst->src[2];
    const int64_t capacity = static_cast<int64_t>(reinterpret_cast<uintptr_t>(userdata));
    llm_spilled_kv_layout layout{};
    GGML_ASSERT(llm_spilled_kv_compute_layout(k, v, capacity, layout));
    GGML_ASSERT(layout.total_bytes <= ggml_nbytes(dst));

    auto * base = static_cast<char *>(dst->data);
    auto * keys = base;
    auto * values = base + layout.v_offset;
    auto * compact_mask = reinterpret_cast<ggml_fp16_t *>(base + layout.mask_offset);
    const auto * k_src = static_cast<const char *>(k->data);
    const auto * v_src = static_cast<const char *>(v->data);
    const auto masked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    // Match sparse Flash Attention visibility (> -FLT_MAX / 2, skipping both -inf and NaN).
    constexpr float neg_limit = -std::numeric_limits<float>::max() * 0.5f;

    std::vector<int32_t> valid;
    if (sel->type == GGML_TYPE_I32) {
        const auto * idxs = static_cast<const int32_t *>(sel->data);
        const int64_t n_idx = sel->ne[0];
        valid.reserve(static_cast<size_t>(std::min<int64_t>(n_idx, capacity)));
        for (int64_t j = 0; j < n_idx; ++j) {
            const int32_t idx = idxs[j];
            if (idx >= 0 && idx < k->ne[2]) {
                valid.push_back(idx);
            }
        }
        std::sort(valid.begin(), valid.end());
    } else {
        const auto * mask = static_cast<const ggml_fp16_t *>(sel->data);
        valid.reserve(static_cast<size_t>(capacity));
        for (int64_t i = 0; i < k->ne[2]; ++i) {
            const ggml_fp16_t m = mask[i];
            if (m == masked || !(ggml_fp16_to_fp32(m) > neg_limit)) {
                continue;
            }
            valid.push_back(static_cast<int32_t>(i));
        }
    }

    const int64_t count = static_cast<int64_t>(valid.size());
    GGML_ASSERT(count <= capacity);

    const int64_t r0 = (count * ith) / nth;
    const int64_t r1 = (count * (ith + 1)) / nth;
    if (sel->type == GGML_TYPE_I32) {
        const auto keep = ggml_fp32_to_fp16(0.0f);
        for (int64_t r = r0; r < r1; ++r) {
            const size_t src_idx = static_cast<size_t>(valid[static_cast<size_t>(r)]);
            std::memcpy(keys   + static_cast<size_t>(r) * layout.k_nb2, k_src + src_idx * k->nb[2], layout.k_nb2);
            std::memcpy(values + static_cast<size_t>(r) * layout.v_nb2, v_src + src_idx * v->nb[2], layout.v_nb2);
            compact_mask[r] = keep;
        }
    } else {
        const auto * mask = static_cast<const ggml_fp16_t *>(sel->data);
        for (int64_t r = r0; r < r1; ++r) {
            const size_t src_idx = static_cast<size_t>(valid[static_cast<size_t>(r)]);
            std::memcpy(keys   + static_cast<size_t>(r) * layout.k_nb2, k_src + src_idx * k->nb[2], layout.k_nb2);
            std::memcpy(values + static_cast<size_t>(r) * layout.v_nb2, v_src + src_idx * v->nb[2], layout.v_nb2);
            compact_mask[r] = mask[src_idx];
        }
    }

    const int64_t tail = capacity - count;
    const int64_t t0 = count + (tail * ith) / nth;
    const int64_t t1 = count + (tail * (ith + 1)) / nth;
    if (t1 > t0) {
        std::memset(keys   + static_cast<size_t>(t0) * layout.k_nb2, 0, static_cast<size_t>(t1 - t0) * layout.k_nb2);
        std::memset(values + static_cast<size_t>(t0) * layout.v_nb2, 0, static_cast<size_t>(t1 - t0) * layout.v_nb2);
        std::fill(compact_mask + t0, compact_mask + t1, masked);
    }

    if (ith == 0) {
        if (layout.v_offset > layout.k_bytes) {
            std::memset(base + layout.k_bytes, 0, layout.v_offset - layout.k_bytes);
        }
        const size_t v_end = layout.v_offset + layout.v_bytes;
        if (layout.mask_offset > v_end) {
            std::memset(base + v_end, 0, layout.mask_offset - v_end);
        }
    }
}

// Single-query spilled sparse Flash Attention. Compact visible rows to a dense KQ_STRIDE-aligned
// prefix [0..capacity) (eliminating 2x sparse-threshold zero-padding) so downstream FlashAttention
// runs dense kernels directly (including native quantized vec/MMA kernels) across all backends.
static inline ggml_tensor * llm_build_spilled_kv_rows(ggml_context * ctx0, int32_t n_kv_max,
        ggml_tensor * & k, ggml_tensor * & v, ggml_tensor * & sel) {
    GGML_ASSERT(&k != &v && &k != &sel && &v != &sel);
    if (n_kv_max <= 0 || !k || !v) {
        return nullptr;
    }
    const int64_t capacity = GGML_PAD(int64_t(n_kv_max), GGML_FLASH_ATTN_KQ_STRIDE);
    const bool sel_ok = sel && ggml_is_vector(sel) && ggml_is_contiguous(sel) &&
        ((sel->type == GGML_TYPE_F16 && sel->ne[0] == k->ne[2]) ||
         (sel->type == GGML_TYPE_I32 && sel->ne[0] >= 1));
    if (capacity >= k->ne[2] || k->ne[2] > INT32_MAX || k->ne[2] != v->ne[2] || k->ne[3] != 1 || v->ne[3] != 1 ||
            !sel_ok ||
            !llm_spilled_kv_type_supported(k->type) || !llm_spilled_kv_type_supported(v->type) ||
            !ggml_is_contiguous(k) || !ggml_is_contiguous(v) ||
            !ggml_backend_tensor_is_ssd_kv(k) || !ggml_backend_tensor_is_ssd_kv(v)) {
        return nullptr;
    }
    llm_spilled_kv_layout layout{};
    if (!llm_spilled_kv_compute_layout(k, v, capacity, layout) ||
            k->nb[1] != layout.k_nb1 || k->nb[2] != layout.k_nb2 ||
            v->nb[1] != layout.v_nb1 || v->nb[2] != layout.v_nb2) {
        return nullptr;
    }
    ggml_tensor * inputs[] = { k, v, sel };
    auto * packed = ggml_custom_4d(ctx0, GGML_TYPE_I8, static_cast<int64_t>(layout.total_bytes), 1, 1, 1,
            inputs, 3, llm_pack_spilled_kv, GGML_N_TASKS_MAX,
            reinterpret_cast<void *>(static_cast<uintptr_t>(capacity)));
    ggml_set_name(packed, "spilled_kv_rows");
    k   = llm_view_3d_from_bytes(ctx0, packed, k->type, k->ne[0], k->ne[1], capacity, layout.k_nb1, layout.k_nb2, 0);
    v   = llm_view_3d_from_bytes(ctx0, packed, v->type, v->ne[0], v->ne[1], capacity, layout.v_nb1, layout.v_nb2, layout.v_offset);
    sel = llm_view_1d_from_bytes(ctx0, packed, GGML_TYPE_F16, capacity, layout.mask_offset);
    return packed;
}

// Minimum active spilled KV bytes (K + V) per layer to execute 1-token decode FlashAttention
// natively on CPU rather than staging K/V over PCIe H2D to a discrete GPU.
static constexpr size_t  LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES   = 2ULL * 1024 * 1024; // 2 MiB
// Lower clamp for the bandwidth-adaptive break-even threshold to avoid routing tiny contexts
// through a GPU->CPU->GPU sync boundary.
static constexpr size_t  LLAMA_SPILLED_KV_CPU_ATTN_FLOOR_BYTES = 1ULL << 20;         // 1 MiB
// Maximum GQA head ratio (n_head / n_head_kv) for CPU-native decode attention.
// Standard MHA/GQA (1..16) is memory-bandwidth bound (local host DRAM beats PCIe H2D);
// absorbed MLA (e.g. rk2 = 64..128) is compute-bound (GPU tensor cores beat CPU even with PCIe copy).
static constexpr int64_t LLAMA_SPILLED_KV_CPU_ATTN_MAX_GQA     = 16;

static inline bool llm_spilled_kv_pos_finite(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

static inline double llm_spilled_kv_select_h2d_gbps(
        const llm_spilled_kv_cpu_decode_costs & costs, bool prefer_pageable = false) noexcept {
    if (prefer_pageable && llm_spilled_kv_pos_finite(costs.pageable_gbps)) {
        return costs.pageable_gbps;
    }
    if (llm_spilled_kv_pos_finite(costs.link_gbps)) {
        return costs.link_gbps;
    }
    if (llm_spilled_kv_pos_finite(costs.pageable_gbps)) {
        return costs.pageable_gbps;
    }
    return 0.0;
}

static inline bool llm_spilled_kv_cpu_decode_is_adaptive(
        const llm_spilled_kv_cpu_decode_costs & costs, bool prefer_pageable = false) noexcept {
    return llm_spilled_kv_select_h2d_gbps(costs, prefer_pageable) > 0.0 &&
           llm_spilled_kv_pos_finite(costs.dram_gbps);
}

static inline double llm_spilled_kv_cpu_decode_type_eff(ggml_type type, int64_t gqa) noexcept {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
            return (gqa <= 8) ? 0.75 : 0.55;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        default:
            return (gqa <= 8) ? 0.60 : 0.45;
    }
}

// Compute the break-even active spilled KV byte footprint (K + V) per layer above which
// 1-token CPU decode attention beats staging K/V over PCIe H2D to a discrete GPU.
// Returns default_min_bytes when either H2D or host DRAM bandwidth is unmeasured, and
// SIZE_MAX when effective CPU KV streaming bandwidth cannot beat PCIe H2D asymptotically.
static inline size_t llm_spilled_kv_cpu_decode_min_bytes(
        const llm_spilled_kv_cpu_decode_costs & costs,
        ggml_type k_type,
        ggml_type v_type,
        int64_t   gqa,
        bool      prefer_pageable = false,
        size_t    default_min_bytes = LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES) noexcept {
    const double h2d_gbps = llm_spilled_kv_select_h2d_gbps(costs, prefer_pageable);
    if (!(h2d_gbps > 0.0 && llm_spilled_kv_pos_finite(costs.dram_gbps))) {
        return default_min_bytes;
    }
    const double eff = std::min(
        llm_spilled_kv_cpu_decode_type_eff(k_type, gqa),
        llm_spilled_kv_cpu_decode_type_eff(v_type, gqa));
    const double cpu_kv_gbps = costs.dram_gbps * eff;
    if (!(cpu_kv_gbps > h2d_gbps) || !std::isfinite(cpu_kv_gbps)) {
        return SIZE_MAX;
    }
    // cpu_fixed_us in place.costs covers a full 3-role MoE expert intercept; halve and clamp
    // to [50, 400] us for single-layer attention wakeup + Q/O sync overhead.
    const double sync_us = llm_spilled_kv_pos_finite(costs.cpu_fixed_us)
        ? std::clamp(costs.cpu_fixed_us * 0.5, 50.0, 400.0)
        : 100.0;
    // 1 GB/s (decimal 1e9 B/s) = 1000 bytes/us.
    // delta_us_per_byte = 1/(h2d*1e3) - 1/(cpu_kv*1e3) = (cpu_kv - h2d) / (h2d * cpu_kv * 1e3).
    const double diff_gbps = cpu_kv_gbps - h2d_gbps;
    if (!(diff_gbps > 0.0)) {
        return SIZE_MAX;
    }
    const double raw_bytes = (sync_us * 1e3) * h2d_gbps * (cpu_kv_gbps / diff_gbps);
    // SIZE_MAX rounds up to 2^64 in IEEE-754 double; keep strictly below to avoid UB on cast.
    constexpr double max_size_d = static_cast<double>(SIZE_MAX / 2);
    if (!std::isfinite(raw_bytes) || raw_bytes >= max_size_d) {
        return SIZE_MAX;
    }
    if (raw_bytes <= static_cast<double>(LLAMA_SPILLED_KV_CPU_ATTN_FLOOR_BYTES)) {
        return LLAMA_SPILLED_KV_CPU_ATTN_FLOOR_BYTES;
    }
    return static_cast<size_t>(std::ceil(raw_bytes));
}

static inline bool llm_spilled_kv_same_storage(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const ggml_tensor * a_base = a->view_src ? a->view_src : a;
    const ggml_tensor * b_base = b->view_src ? b->view_src : b;
    return a_base == b_base && a->view_offs == b->view_offs;
}

// Whether sched contains at least one discrete (non-unified-memory) GPU backend.
// Optionally reports whether any unified-memory GPU backend is also present.
static inline bool llm_spilled_kv_sched_has_discrete_gpu(
        ggml_backend_sched_t sched, bool * out_has_unified_gpu = nullptr) {
    bool has_discrete = false;
    bool has_unified  = false;
    if (sched != nullptr) {
        const int n_backends = ggml_backend_sched_get_n_backends(sched);
        for (int i = 0; i < n_backends; ++i) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
            ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
            if (!dev) {
                continue;
            }
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                continue;
            }
            if (ssd::gpu::shares_host_memory(dev)) {
                has_unified = true;
            } else if (type == GGML_BACKEND_DEVICE_TYPE_GPU) {
                has_discrete = true;
            }
        }
    }
    if (out_has_unified_gpu) {
        *out_has_unified_gpu = has_unified;
    }
    return has_discrete;
}

// Active K + V bytes read per 1-token decode step for pre-permute K/V views
// ([DK, n_head_kv, n_kv, 1] and [DV, n_head_kv, n_kv, 1]).
static inline size_t llm_spilled_kv_active_bytes_pre_permute(
        const ggml_tensor * k, const ggml_tensor * v, int64_t n_kv_max) {
    if (!k || !v || k->ne[2] <= 0 || v->ne[2] <= 0) {
        return 0;
    }
    const int64_t active_rows = (n_kv_max > 0)
        ? std::min<int64_t>(n_kv_max, k->ne[2])
        : k->ne[2];
    if (active_rows <= 0) {
        return 0;
    }
    const size_t k_row   = k->nb[2];
    const size_t v_row   = llm_spilled_kv_same_storage(k, v) ? 0 : v->nb[2];
    const size_t per_tok = k_row <= SIZE_MAX - v_row ? k_row + v_row : SIZE_MAX;
    const size_t rows    = static_cast<size_t>(active_rows);
    if (per_tok > 0 && rows > SIZE_MAX / per_tok) {
        return SIZE_MAX;
    }
    return rows * per_tok;
}

// Active K + V bytes read by a GGML_OP_FLASH_ATTN_EXT node (post-permute K/V:
// [DK, n_kv, n_head_kv, 1] and [DV, n_kv, n_head_kv, 1]).
static inline size_t llm_spilled_kv_active_bytes_fa(const ggml_tensor * fa) {
    if (!fa || fa->op != GGML_OP_FLASH_ATTN_EXT || !fa->src[1] || !fa->src[2]) {
        return 0;
    }
    const ggml_tensor * k    = fa->src[1];
    const ggml_tensor * v    = fa->src[2];
    const ggml_tensor * mask = fa->src[3];
    int64_t active_rows = k->ne[1];
    if (mask != nullptr) {
        const enum ggml_flash_attn_mask_mode mode = ggml_flash_attn_ext_get_mask_mode(fa);
        if (mode == GGML_FLASH_ATTN_MASK_SPARSE_IDX) {
            int32_t n_kv_max = 0;
            std::memcpy(&n_kv_max, fa->op_params + 4, sizeof(n_kv_max));
            active_rows = (n_kv_max > 0)
                ? std::min<int64_t>(n_kv_max, mask->ne[0])
                : mask->ne[0];
        }
    }
    if (active_rows <= 0) {
        return 0;
    }
    const size_t k_row   = k->nb[1];
    const size_t v_row   = llm_spilled_kv_same_storage(k, v) ? 0 : v->nb[1];
    const size_t per_tok = k_row <= SIZE_MAX - v_row ? k_row + v_row : SIZE_MAX;
    const size_t rows    = static_cast<size_t>(active_rows);
    if (per_tok > 0 && rows > SIZE_MAX / per_tok) {
        return SIZE_MAX;
    }
    return rows * per_tok;
}

// Decide whether 1-token decode FlashAttention over host-spilled KV (pre-permute Q/K/V)
// should execute natively on CPU instead of copying K/V over PCIe H2D to a discrete GPU.
static inline bool llm_spilled_kv_should_use_cpu_decode(
        ggml_backend_sched_t sched,
        ggml_backend_t       backend_cpu,
        const ggml_tensor  * q,
        const ggml_tensor  * k,
        const ggml_tensor  * v,
        const ggml_tensor  * kq_mask,
        const ggml_tensor  * v_mla,
        int64_t              n_kv_max,
        bool                 v_trans,
        bool               * out_has_unified_gpu = nullptr,
        size_t               min_bytes = LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES,
        const llm_spilled_kv_cpu_decode_costs * costs = nullptr,
        bool                 prefer_pageable = false,
        bool               * out_pinned_eligible = nullptr) {
    if (out_has_unified_gpu) {
        *out_has_unified_gpu = false;
    }
    if (out_pinned_eligible) {
        *out_pinned_eligible = false;
    }
    if (!sched || !backend_cpu || ggml_backend_sched_get_n_backends(sched) <= 1) {
        return false;
    }
    if (!q || !k || !v || v_trans || v_mla != nullptr) {
        return false;
    }
    // 1-token single-stream decode only; prefill and multi-token batches stay on GPU.
    if (q->type != GGML_TYPE_F32 || q->ne[2] != 1 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) {
        return false;
    }
    // Both K and V must reside in host-spilled SSD_KV buffers with row-contiguous heads.
    if (!ggml_backend_tensor_is_ssd_kv(k) || !ggml_backend_tensor_is_ssd_kv(v)) {
        return false;
    }
    // Keep Tier-3 SSD-backed layers on the GPU's async direct-I/O streaming pipeline
    // (io_uring / IoRing / pool_ring) instead of forcing synchronous CPU mmap page faults.
    if (ggml_backend_sched_kv_has_direct_stream(sched, k) ||
        ggml_backend_sched_kv_has_direct_stream(sched, v)) {
        return false;
    }
    if (k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type)) {
        return false;
    }
    // Match GQA-tiled CPU decode kernel constraints and avoid compute-bound MLA regimes.
    const int64_t n_head    = q->ne[1];
    const int64_t n_head_kv = k->ne[1];
    if (n_head <= 0 || n_head_kv <= 0 || n_head_kv != v->ne[1] || (n_head % n_head_kv) != 0) {
        return false;
    }
    const int64_t gqa = n_head / n_head_kv;
    if (gqa > LLAMA_SPILLED_KV_CPU_ATTN_MAX_GQA) {
        return false;
    }
    // For sparse index masks, require n_kv_max >= mask->ne[0] so the GQA-tiled split-KV kernel triggers.
    if (n_kv_max > 0 && kq_mask != nullptr && kq_mask->type == GGML_TYPE_I32 && n_kv_max < kq_mask->ne[0]) {
        return false;
    }
    // Only route to CPU on discrete GPUs; unified-memory GPUs access host DRAM directly.
    if (!llm_spilled_kv_sched_has_discrete_gpu(sched, out_has_unified_gpu)) {
        return false;
    }
    const size_t active_bytes = llm_spilled_kv_active_bytes_pre_permute(k, v, n_kv_max);
    if (!prefer_pageable && active_bytes >= min_bytes) {
        if (out_pinned_eligible) {
            *out_pinned_eligible = true;
        }
        if (costs != nullptr) {
            if (costs->pinned_override == LLM_SPILLED_KV_ROUTE_FORCE_GPU) {
                return false;
            }
            if (costs->pinned_override == LLM_SPILLED_KV_ROUTE_FORCE_CPU) {
                return true;
            }
        }
    }
    const size_t effective_min_bytes = costs
        ? llm_spilled_kv_cpu_decode_min_bytes(*costs, k->type, v->type, gqa, prefer_pageable, min_bytes)
        : min_bytes;
    if (effective_min_bytes == SIZE_MAX) {
        return false;
    }
    return active_bytes >= effective_min_bytes;
}

#endif // !LLAMA_ATTN_SPILL_TYPES_ONLY && !LLAMA_ATTN_SPILL_H
