// SPDX-License-Identifier: Apache-2.0
// Tests Host-RAM Spilled KV 1-Token Decode CPU-Native FlashAttention:
// 1. GQA-tiled CPU GGML_OP_FLASH_ATTN_EXT numerical parity across KV types (F32, F16, BF16,
//    Q8_0, Q4_0, mixed), GQA ratios (1, 4, 8, 12), head dims (64, 128, 256, MLA DV!=DK),
//    masks (none, dense shared F16, dense per-head F16, range I32, sparse I32), sinks,
//    logit softcapping, ALiBi, and multi-threading (1 vs 8 threads).
// 2. Host-RAM spilled KV CPU-native routing policy (discrete GPU vs unified-memory GPU,
//    1-token decode vs prefill, VRAM-resident vs SSD_KV, active-bytes threshold, MLA guard,
//    v_trans guard, sparse mask guards).
// 3. End-to-end ggml_backend_sched placement & execution verifying zero PCIe KV staging,
//    zero kq_mask copy, and exact numerical output on fake discrete GPU, fake unified GPU,
//    and real hardware GPU when available.

#include "llama-attn-spill.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

bool require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
    return ok;
}

// Fill tensor with deterministic random floats quantized to tensor->type.
std::vector<float> fill_tensor_quantized(ggml_tensor * t, std::mt19937 & rng, float scale = 0.5f) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> src(static_cast<size_t>(ne0 * nrows));
    for (float & v : src) {
        v = dist(rng);
    }

    const size_t row_bytes = ggml_row_size(t->type, ne0);
    std::vector<uint8_t> raw(static_cast<size_t>(nrows) * row_bytes);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(raw.data(), src.data(), raw.size());
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(raw.data()), ne0 * nrows);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src.data(), reinterpret_cast<ggml_bf16_t *>(raw.data()), ne0 * nrows);
    } else {
        ggml_quantize_chunk(t->type, src.data(), raw.data(), 0, nrows, ne0, nullptr);
    }
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());

    // Return the dequantized float values actually stored in t for exact reference comparison.
    std::vector<float> deq(static_cast<size_t>(ne0 * nrows));
    if (t->type == GGML_TYPE_F32) {
        deq = src;
    } else {
        const ggml_to_float_t to_f32 = ggml_get_type_traits(t->type)->to_float;
        for (int64_t r = 0; r < nrows; ++r) {
            to_f32(raw.data() + static_cast<size_t>(r) * row_bytes,
                   deq.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0), ne0);
        }
    }
    return deq;
}

struct fa_case {
    const char * name;
    ggml_type    type_k;
    ggml_type    type_v;
    int64_t      dk;
    int64_t      dv;
    int64_t      n_head;
    int64_t      n_head_kv;
    int64_t      n_kv;
    int          mask_kind; // 0=none, 1=dense_shared, 2=dense_per_head, 3=range, 4=range_empty, 5=sparse_idx
    bool         use_sinks;
    float        max_bias;
    float        softcap;
    int          n_threads;
    float        tol_vs_f64;
};

// Independent double-precision CPU reference for 1-token decode FlashAttention.
std::vector<float> compute_fa_reference_f64(
        const fa_case & tc,
        const std::vector<float> & q_f32,
        const std::vector<float> & k_f32,
        const std::vector<float> & v_f32,
        const std::vector<ggml_fp16_t> & dense_mask,
        int64_t dense_mask_heads,
        const int32_t * range_mask,
        const std::vector<int32_t> & sparse_idx,
        const std::vector<float> & sinks_f32,
        float scale) {
    const int64_t dk = tc.dk;
    const int64_t dv = tc.dv;
    const int64_t n_head = tc.n_head;
    const int64_t n_head_kv = tc.n_head_kv;
    const int64_t rk2 = n_head / n_head_kv;
    const int64_t n_kv = tc.n_kv;

    const uint32_t n_head_log2 = 1u << static_cast<uint32_t>(std::floor(std::log2(double(n_head))));
    const double m0 = std::pow(2.0, -double(tc.max_bias) / double(n_head_log2));
    const double m1 = std::pow(2.0, -double(tc.max_bias * 0.5f) / double(n_head_log2));

    // Pre-permute layout for K/V in our test buffers is [D, n_head_kv, n_kv] -> row = ic * n_head_kv + ik2.
    std::vector<float> out(static_cast<size_t>(dv * n_head), 0.0f);

    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t ik2 = h / rk2;
        const double slope = (tc.max_bias > 0.0f)
            ? (uint32_t(h) < n_head_log2
                ? std::pow(m0, double(h + 1))
                : std::pow(m1, double(2 * (uint32_t(h) - n_head_log2) + 1)))
            : 1.0;

        std::vector<int64_t> idxs;
        std::vector<double> biases;
        if (tc.mask_kind == 0) {
            for (int64_t ic = 0; ic < n_kv; ++ic) {
                idxs.push_back(ic);
                biases.push_back(0.0);
            }
        } else if (tc.mask_kind == 1 || tc.mask_kind == 2) {
            const int64_t mh = h % dense_mask_heads;
            for (int64_t ic = 0; ic < n_kv; ++ic) {
                const float mv = ggml_fp16_to_fp32(dense_mask[static_cast<size_t>(mh * n_kv + ic)]);
                if (mv == -INFINITY) {
                    continue;
                }
                idxs.push_back(ic);
                biases.push_back(slope * double(mv));
            }
        } else if (tc.mask_kind == 3 || tc.mask_kind == 4) {
            const int64_t lo = std::max<int64_t>(0, std::min<int64_t>(n_kv, range_mask[0]));
            const int64_t hi = std::max<int64_t>(lo, std::min<int64_t>(n_kv, range_mask[1]));
            for (int64_t ic = lo; ic < hi; ++ic) {
                idxs.push_back(ic);
                biases.push_back(0.0);
            }
        } else if (tc.mask_kind == 5) {
            for (int32_t idx : sparse_idx) {
                if (idx >= 0 && idx < n_kv) {
                    idxs.push_back(idx);
                    biases.push_back(0.0);
                }
            }
        }

        double max_s = -std::numeric_limits<double>::infinity();
        std::vector<double> logits(idxs.size());
        for (size_t i = 0; i < idxs.size(); ++i) {
            const int64_t ic = idxs[i];
            const float * qp = q_f32.data() + static_cast<size_t>(h * dk);
            const float * kp = k_f32.data() + static_cast<size_t>((ic * n_head_kv + ik2) * dk);
            double dot = 0.0;
            for (int64_t d = 0; d < dk; ++d) {
                dot += double(qp[d]) * double(kp[d]);
            }
            double s = dot * double(scale);
            if (tc.softcap != 0.0f) {
                s = double(tc.softcap) * std::tanh(s / double(tc.softcap));
            }
            s += biases[i];
            logits[i] = s;
            if (s > max_s) {
                max_s = s;
            }
        }

        if (tc.use_sinks) {
            const double sk = double(sinks_f32[static_cast<size_t>(h)]);
            if (sk > max_s) {
                max_s = sk;
            }
        }

        double sum_w = 0.0;
        std::vector<double> acc(static_cast<size_t>(dv), 0.0);
        if (std::isfinite(max_s)) {
            for (size_t i = 0; i < idxs.size(); ++i) {
                const double w = std::exp(logits[i] - max_s);
                sum_w += w;
                const int64_t ic = idxs[i];
                const float * vp = v_f32.data() + static_cast<size_t>((ic * n_head_kv + ik2) * dv);
                for (int64_t d = 0; d < dv; ++d) {
                    acc[static_cast<size_t>(d)] += w * double(vp[d]);
                }
            }
            if (tc.use_sinks) {
                sum_w += std::exp(double(sinks_f32[static_cast<size_t>(h)]) - max_s);
            }
        }

        if (sum_w != 0.0) {
            for (int64_t d = 0; d < dv; ++d) {
                out[static_cast<size_t>(h * dv + d)] = static_cast<float>(acc[static_cast<size_t>(d)] / sum_w);
            }
        }
    }
    return out;
}

bool run_cpu_fa_case(ggml_backend_t cpu, const fa_case & tc, uint32_t seed) {
    std::mt19937 rng(seed);
    const float scale = 1.0f / std::sqrt(static_cast<float>(tc.dk));

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
    // Build pre-permute tensors matching llama-graph.cpp layout:
    // Q: [DK, n_head, 1, 1], K: [DK, n_head_kv, n_kv, 1], V: [DV, n_head_kv, n_kv, 1]
    ggml_tensor * q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.dk, tc.n_head,    1,       1);
    ggml_tensor * k_raw = ggml_new_tensor_4d(ctx, tc.type_k,     tc.dk, tc.n_head_kv, tc.n_kv, 1);
    ggml_tensor * v_raw = ggml_new_tensor_4d(ctx, tc.type_v,     tc.dv, tc.n_head_kv, tc.n_kv, 1);

    ggml_tensor * mask  = nullptr;
    int64_t dense_mask_heads = 1;
    std::vector<ggml_fp16_t> dense_mask_data;
    int32_t range_data[2] = { 0, 0 };
    std::vector<int32_t> sparse_data;

    if (tc.mask_kind == 1 || tc.mask_kind == 2) {
        dense_mask_heads = (tc.mask_kind == 2) ? tc.n_head : 1;
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.n_kv, 1, dense_mask_heads, 1);
    } else if (tc.mask_kind == 3 || tc.mask_kind == 4) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 1, 1, 1);
    } else if (tc.mask_kind == 5) {
        const int64_t n_idx = std::min<int64_t>(tc.n_kv, 192);
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_idx, 1, 1, 1);
    }

    ggml_tensor * sinks = tc.use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_head) : nullptr;

    ggml_tensor * q = ggml_permute(ctx, q_raw, 0, 2, 1, 3);
    ggml_tensor * k = ggml_permute(ctx, k_raw, 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(ctx, v_raw, 0, 2, 1, 3);

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, tc.max_bias, tc.softcap);
    if (sinks) {
        ggml_flash_attn_ext_add_sinks(fa, sinks);
    }
    if (tc.mask_kind == 3 || tc.mask_kind == 4) {
        ggml_flash_attn_ext_set_mask_mode(fa, GGML_FLASH_ATTN_MASK_RANGE);
    } else if (tc.mask_kind == 5) {
        ggml_flash_attn_ext_set_mask_mode(fa, GGML_FLASH_ATTN_MASK_SPARSE_IDX);
        ggml_flash_attn_ext_set_n_kv_max(fa, static_cast<int32_t>(mask->ne[0]));
    }
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) {
        ggml_free(ctx);
        return require(false, "alloc cpu test tensors");
    }

    const std::vector<float> q_f32 = fill_tensor_quantized(q_raw, rng, 0.75f);
    const std::vector<float> k_f32 = fill_tensor_quantized(k_raw, rng, 0.75f);
    const std::vector<float> v_f32 = fill_tensor_quantized(v_raw, rng, 0.75f);

    if (tc.mask_kind == 1 || tc.mask_kind == 2) {
        dense_mask_data.resize(static_cast<size_t>(dense_mask_heads * tc.n_kv));
        std::uniform_real_distribution<float> bdist(-0.5f, 0.25f);
        for (int64_t mh = 0; mh < dense_mask_heads; ++mh) {
            for (int64_t ic = 0; ic < tc.n_kv; ++ic) {
                // Mask out ~20% of tokens (with different positions per head when per-head)
                const bool masked = ((ic + mh * 7) % 5 == 0) || (ic >= tc.n_kv - 13);
                float mv = masked ? -INFINITY : ((tc.max_bias > 0.0f) ? -0.02f * float(tc.n_kv - 1 - ic) : (ic % 3 == 0 ? bdist(rng) : 0.0f));
                dense_mask_data[static_cast<size_t>(mh * tc.n_kv + ic)] = ggml_fp32_to_fp16(mv);
            }
        }
        ggml_backend_tensor_set(mask, dense_mask_data.data(), 0, dense_mask_data.size() * sizeof(ggml_fp16_t));
    } else if (tc.mask_kind == 3) {
        range_data[0] = 17;
        range_data[1] = static_cast<int32_t>(tc.n_kv - 23);
        ggml_backend_tensor_set(mask, range_data, 0, sizeof(range_data));
    } else if (tc.mask_kind == 4) {
        range_data[0] = 42;
        range_data[1] = 42;
        ggml_backend_tensor_set(mask, range_data, 0, sizeof(range_data));
    } else if (tc.mask_kind == 5) {
        const int64_t n_idx = mask->ne[0];
        sparse_data.resize(static_cast<size_t>(n_idx));
        std::vector<int32_t> perm(static_cast<size_t>(tc.n_kv));
        for (int64_t i = 0; i < tc.n_kv; ++i) {
            perm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t i = 0; i < n_idx; ++i) {
            // Mix valid unique indices with occasional out-of-range -1 sentinels.
            sparse_data[static_cast<size_t>(i)] = (i % 19 == 0) ? -1 : perm[static_cast<size_t>(i)];
        }
        ggml_backend_tensor_set(mask, sparse_data.data(), 0, sparse_data.size() * sizeof(int32_t));
    }

    std::vector<float> sinks_f32;
    if (sinks) {
        sinks_f32.resize(static_cast<size_t>(tc.n_head));
        std::uniform_real_distribution<float> sdist(-1.0f, 3.0f);
        for (float & s : sinks_f32) {
            s = sdist(rng);
        }
        ggml_backend_tensor_set(sinks, sinks_f32.data(), 0, sinks_f32.size() * sizeof(float));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);

    ggml_backend_cpu_set_n_threads(cpu, tc.n_threads);
    ggml_backend_cpu_set_use_ref(cpu, false);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return require(false, tc.name);
    }

    std::vector<float> got(static_cast<size_t>(tc.dv * tc.n_head));
    ggml_backend_tensor_get(fa, got.data(), 0, got.size() * sizeof(float));

    // Also run ggml's built-in reference path (use_ref=true) for cross-check.
    ggml_backend_cpu_set_use_ref(cpu, true);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return require(false, "use_ref compute");
    }
    std::vector<float> got_ref(static_cast<size_t>(tc.dv * tc.n_head));
    ggml_backend_tensor_get(fa, got_ref.data(), 0, got_ref.size() * sizeof(float));
    ggml_backend_cpu_set_use_ref(cpu, false);

    const std::vector<float> ref_f64 = compute_fa_reference_f64(
        tc, q_f32, k_f32, v_f32, dense_mask_data, dense_mask_heads, range_data, sparse_data, sinks_f32, scale);

    float max_diff_f64 = 0.0f;
    float max_diff_ref = 0.0f;
    bool finite_ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            finite_ok = false;
            break;
        }
        max_diff_f64 = std::max(max_diff_f64, std::fabs(got[i] - ref_f64[i]));
        max_diff_ref = std::max(max_diff_ref, std::fabs(got[i] - got_ref[i]));
    }

    // For F16 V, legacy use_ref accumulates in FP16 so allow a looser ref tolerance while
    // keeping a strict check against the exact f64 ground truth!
    const float tol_vs_ref = (tc.type_v == GGML_TYPE_F16) ? 1.5e-2f : tc.tol_vs_f64;

    bool ok = finite_ok && max_diff_f64 <= tc.tol_vs_f64 && max_diff_ref <= tol_vs_ref;
    if (!ok) {
        std::fprintf(stderr, "FAIL: [%s] finite=%d max_diff_f64=%.6g (tol=%.6g) max_diff_ref=%.6g (tol=%.6g)\n",
            tc.name, int(finite_ok), double(max_diff_f64), double(tc.tol_vs_f64),
            double(max_diff_ref), double(tol_vs_ref));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

bool test_cpu_fa_numerical_parity(ggml_backend_t cpu) {
    const std::vector<fa_case> cases = {
        // { name, type_k, type_v, dk, dv, n_head, n_head_kv, n_kv, mask_kind, sinks, max_bias, softcap, n_threads, tol_f64 }
        { "f16_gqa8_d256_n512_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  512, 0, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "f16_gqa8_d256_n130_t1",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  130, 1, false, 0.0f,  0.0f, 1, 2.0e-3f },
        { "f16_gqa8_d256_n130_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  256, 256, 16, 2,  130, 1, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "f32_mha_d64_n256_t4",       GGML_TYPE_F32,  GGML_TYPE_F32,   64,  64,  8, 8,  256, 0, false, 0.0f,  0.0f, 4, 1.0e-4f },
        { "bf16_gqa4_d128_n300_t8",    GGML_TYPE_BF16, GGML_TYPE_BF16, 128, 128, 16, 4,  300, 1, false, 0.0f,  0.0f, 8, 5.0e-3f },
        { "bf16_gqa8_d256_n512_t8",    GGML_TYPE_BF16, GGML_TYPE_BF16, 256, 256, 16, 2,  512, 3, false, 0.0f,  0.0f, 8, 5.0e-3f },
        { "q8_0_gqa8_d256_n512_t8",    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256, 16, 2,  512, 0, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "q8_0_gqa4_d128_n192_t4",    GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 4,  192, 1, false, 0.0f,  0.0f, 4, 1.5e-2f },
        { "q8_0_nheadkv1_d256_t8",     GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 256, 256,  8, 1,  320, 0, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "q4_0_gqa8_d128_n256_t8",    GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 128, 128, 16, 2,  256, 0, false, 0.0f,  0.0f, 8, 2.0e-2f },
        { "mixed_q8_k_f16_v_t8",       GGML_TYPE_Q8_0, GGML_TYPE_F16,  128, 128, 16, 2,  256, 1, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "mixed_f16_k_q8_v_t8",       GGML_TYPE_F16,  GGML_TYPE_Q8_0, 128, 128, 16, 2,  256, 1, false, 0.0f,  0.0f, 8, 3.0e-3f },
        { "gqa12_partial_tile_t8",     GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 24, 2,  320, 1, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "mla_dv_ne_dk_t8",           GGML_TYPE_F16,  GGML_TYPE_F16,  192, 128, 16, 1,  300, 0, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "per_head_mask_t8",          GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 4,  256, 2, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "range_mask_t8",             GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 2,  400, 3, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "range_mask_empty_sinks_t4", GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128,  8, 2,  256, 4, true,  0.0f,  0.0f, 4, 1.0e-5f },
        { "sparse_idx_f16_t8",         GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 2,  512, 5, false, 0.0f,  0.0f, 8, 2.0e-3f },
        { "sparse_idx_q8_0_t8",        GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 128, 128, 16, 2,  512, 5, false, 0.0f,  0.0f, 8, 1.5e-2f },
        { "sinks_softcap_t8",          GGML_TYPE_F16,  GGML_TYPE_F16,  128, 128, 16, 2,  384, 1, true,  0.0f, 30.0f, 8, 2.0e-3f },
        { "alibi_shared_mask_t8",      GGML_TYPE_F16,  GGML_TYPE_F16,   64,  64, 12, 4,  300, 1, false, 8.0f,  0.0f, 8, 2.0e-3f },
        { "alibi_per_head_mask_t8",    GGML_TYPE_F16,  GGML_TYPE_F16,   64,  64, 12, 4,  300, 2, false, 8.0f,  0.0f, 8, 2.0e-3f },
    };

    bool ok = true;
    for (size_t i = 0; i < cases.size(); ++i) {
        ok = run_cpu_fa_case(cpu, cases[i], 1000u + static_cast<uint32_t>(i)) && ok;
    }
    return ok;
}

// Minimal fake GPU backend (either discrete or unified memory) backed by CPU execution,
// enabling deterministic scheduler placement & execution tests on any CI machine.
struct fake_gpu {
    ggml_backend_buffer_type buft;
    ggml_backend_reg reg;
    ggml_backend_device device;
    ggml_backend backend;
    bool unified;
    enum ggml_backend_dev_type dtype;

    static bool is_host_false(ggml_backend_buffer_type_t) { return false; }
    static ggml_backend_buffer_type_t get_buft(ggml_backend_dev_t dev) {
        return &static_cast<fake_gpu *>(dev->context)->buft;
    }
    static enum ggml_backend_dev_type dev_type(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->dtype;
    }
    static const char * dev_name(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->unified ? "FakeUnifiedGPU" : "FakeDiscreteGPU";
    }
    static bool supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) {
        return b == &static_cast<fake_gpu *>(dev->context)->buft;
    }
    static bool supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
        return op->op != GGML_OP_CUSTOM;
    }
    static bool shares_host_memory(ggml_backend_dev_t dev) {
        return static_cast<fake_gpu *>(dev->context)->unified;
    }
    static void * kv_create(ggml_backend_t, ggml_backend_buffer_type_t) {
        static int dummy_ctx = 1;
        return &dummy_ctx;
    }
    static void   kv_destroy(void *) {}
    static uint64_t kv_record_release(void *, ggml_backend_t) { return 1; }
    static bool   kv_wait_release(void *, uint64_t) { return true; }
    static bool   kv_copy_h2d(void *, struct ggml_tensor * dst, size_t dst_off, const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        return true;
    }
    static uint64_t kv_record_ready(void *) { return 1; }
    static bool   kv_wait_ready(void *, ggml_backend_t, uint64_t) { return true; }
    static bool   kv_wait_host_read(void *, uint64_t) { return true; }
    static bool   kv_patch_h2d(void *, ggml_backend_t, struct ggml_tensor * dst, size_t dst_off, const void * src, size_t nbytes) {
        if (!dst || !dst->data || !src) { return false; }
        std::memcpy(static_cast<uint8_t *>(dst->data) + dst_off, src, nbytes);
        return true;
    }
    static void   kv_synchronize(void *) {}
    static const struct ggml_backend_kv_stream_i * get_kv_stream_v1() {
        static const ggml_backend_kv_stream_i api = {
            GGML_BACKEND_KV_STREAM_VERSION,
            sizeof(ggml_backend_kv_stream_i),
            0,
            kv_create, kv_destroy, kv_record_release, kv_wait_release,
            kv_copy_h2d, kv_record_ready, kv_wait_ready, kv_wait_host_read,
            kv_patch_h2d, kv_synchronize,
        };
        return &api;
    }
    static void * get_proc_address(ggml_backend_reg_t, const char * name) {
        if (std::strcmp(name, "ggml_backend_ssd_dev_shares_host_memory") == 0) {
            return reinterpret_cast<void *>(&shares_host_memory);
        }
        return nullptr;
    }
    static void * get_proc_address_with_kv_stream(ggml_backend_reg_t r, const char * name) {
        if (std::strcmp(name, GGML_BACKEND_KV_STREAM_PROC_NAME) == 0) {
            return reinterpret_cast<void *>(&get_kv_stream_v1);
        }
        return get_proc_address(r, name);
    }
    static const char * backend_name(ggml_backend_t b) {
        return dev_name(b->device);
    }

    void init(ggml_backend_t cpu, bool is_unified, enum ggml_backend_dev_type dev_t = GGML_BACKEND_DEVICE_TYPE_GPU,
              bool enable_kv_stream = false) {
        unified = is_unified;
        dtype   = dev_t;

        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        buft = *cpu_buft;
        buft.iface.is_host = is_host_false;
        buft.device = &device;

        reg = *ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        reg.iface.get_proc_address = enable_kv_stream ? get_proc_address_with_kv_stream : get_proc_address;

        device = *ggml_backend_get_device(cpu);
        device.reg = &reg;
        device.context = this;
        device.iface.get_name = dev_name;
        device.iface.get_type = dev_type;
        device.iface.get_buffer_type = get_buft;
        device.iface.supports_buft = supports_buft;
        device.iface.supports_op = supports_op;

        backend = *cpu;
        backend.device = &device;
        backend.iface.get_name = backend_name;
    }
};

bool test_routing_policy(ggml_backend_t cpu) {
    fake_gpu discrete_gpu;
    discrete_gpu.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU);
    fake_gpu unified_gpu;
    unified_gpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_GPU);
    fake_gpu igpu;
    igpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_IGPU);

    ggml_backend_t d_backends[2] = { &discrete_gpu.backend, cpu };
    ggml_backend_t u_backends[2] = { &unified_gpu.backend,  cpu };
    ggml_backend_t i_backends[2] = { &igpu.backend,         cpu };
    ggml_backend_sched_t d_sched = ggml_backend_sched_new(d_backends, nullptr, 2, 128, false, false);
    ggml_backend_sched_t u_sched = ggml_backend_sched_new(u_backends, nullptr, 2, 128, false, false);
    ggml_backend_sched_t i_sched = ggml_backend_sched_new(i_backends, nullptr, 2, 128, false, false);

    // Allocate spilled (SSD_KV) and resident K/V backing buffers.
    // Shape: DK=256, n_head=16, n_head_kv=2, n_kv=2048 -> K+V = 2048 * (1024 + 1024) = 4 MiB (>= 2 MiB threshold).
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
    const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2, n_kv = 2048;

    ggml_tensor * q_dec  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 1, 1);
    ggml_tensor * q_pre  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 16, 1);
    ggml_tensor * q_mla  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, 128, 1, 1);
    ggml_tensor * k_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_tensor * k_sm   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, 256,  1); // 512 KiB < 2 MiB
    ggml_tensor * v_sm   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, 256,  1);
    ggml_tensor * k_vram = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_vram = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_tensor * m_sp   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1536, 1, 1, 1); // 3 MiB active sparse
    ggml_tensor * v_mla  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, DV, DV);

    ggml_backend_buffer_t host_buf = ggml_backend_alloc_buffer(cpu, 16ULL * 1024 * 1024);
    ggml_backend_buffer_set_usage(host_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
    k_sp->buffer = host_buf;
    v_sp->buffer = host_buf;
    k_sm->buffer = host_buf;
    v_sm->buffer = host_buf;

    ggml_backend_buffer_t vram_buf = ggml_backend_alloc_buffer(&discrete_gpu.backend, 16ULL * 1024 * 1024);
    k_vram->buffer = vram_buf;
    v_vram->buffer = vram_buf;

    bool ok = true;
    ok = require(llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "discrete GPU + spilled KV + 1-token decode routes to CPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_pre, k_sp, v_sp, nullptr, nullptr, 0, false),
        "prefill (n_tokens=16) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_vram, v_vram, nullptr, nullptr, 0, false),
        "VRAM-resident KV stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(u_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "unified-memory GPU stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(i_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, false),
        "IGPU stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sm, v_sm, nullptr, nullptr, 0, false),
        "spilled KV below threshold stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, v_mla, 0, false),
        "absorbed MLA (v_mla != nullptr) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_mla, k_sp, v_sp, nullptr, nullptr, 0, false),
        "high GQA ratio (rk2=64 > 16) stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, nullptr, nullptr, 0, true),
        "transposed V stays on GPU") && ok;
    ok = require(llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 1536, false),
        "sparse I32 mask above threshold with n_kv_max >= ne[0] routes to CPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 1024, false),
        "sparse I32 mask with n_kv_max < ne[0] stays on GPU") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(d_sched, cpu, q_dec, k_sp, v_sp, m_sp, nullptr, 256, false),
        "sparse mask below active-bytes threshold stays on GPU") && ok;

    ggml_backend_buffer_free(vram_buf);
    ggml_backend_buffer_free(host_buf);
    ggml_free(ctx);
    ggml_backend_sched_free(i_sched);
    ggml_backend_sched_free(u_sched);
    ggml_backend_sched_free(d_sched);
    return ok;
}

bool test_adaptive_cost_gating(ggml_backend_t cpu) {
    bool ok = true;
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // 1. operator== / operator!= (for llm_graph_params::allow_reuse)
    {
        llm_spilled_kv_cpu_decode_costs a{ 24.0, 14.0, 80.0, 200.0 };
        llm_spilled_kv_cpu_decode_costs b = a;
        llm_spilled_kv_cpu_decode_costs c = a;
        c.dram_gbps = 64.0;
        ok = require(a == b && !(a != b), "costs equality") && ok;
        ok = require(a != c && !(a == c), "costs inequality") && ok;
        llm_spilled_kv_cpu_decode_costs n{ qnan, 0.0, 80.0, 0.0 };
        ok = require(!(n == n) && (n != n), "costs NaN conservatively non-equal") && ok;
    }

    // 2. Default fallback when either H2D or DRAM rate is missing/zero/non-finite
    {
        const size_t custom_def = 3ULL << 20;
        llm_spilled_kv_cpu_decode_costs empty{};
        llm_spilled_kv_cpu_decode_costs link_only{ 24.0, 0.0, 0.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs page_only{ 0.0, 14.0, 0.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs dram_only{ 0.0, 0.0, 80.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs neg_link{ -10.0, 0.0, 80.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs neg_dram{ 24.0, 0.0, -80.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs nan_link{ qnan, 0.0, 80.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs inf_dram{ 24.0, 0.0, pinf, 0.0 };
        llm_spilled_kv_cpu_decode_costs ninf_dram{ 24.0, 0.0, ninf, 0.0 };
        ok = require(!llm_spilled_kv_cpu_decode_is_adaptive(empty), "empty costs not adaptive") && ok;
        ok = require(!llm_spilled_kv_cpu_decode_is_adaptive(link_only), "link-only not adaptive") && ok;
        ok = require(!llm_spilled_kv_cpu_decode_is_adaptive(dram_only), "dram-only not adaptive") && ok;
        for (const auto & c : { empty, link_only, page_only, dram_only, neg_link, neg_dram, nan_link, inf_dram, ninf_dram }) {
            ok = require(llm_spilled_kv_cpu_decode_min_bytes(c, GGML_TYPE_F16, GGML_TYPE_F16, 8) ==
                         LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, "missing/invalid cost falls back to 2 MiB") && ok;
            ok = require(llm_spilled_kv_cpu_decode_min_bytes(c, GGML_TYPE_F16, GGML_TYPE_F16, 8, false, custom_def) ==
                         custom_def, "missing/invalid cost respects custom default_min_bytes") && ok;
        }
    }

    // 3. Slow PCIe clamps eagerly to 1 MiB floor
    {
        llm_spilled_kv_cpu_decode_costs slow_pcie{ 3.0, 0.0, 80.0, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(slow_pcie, GGML_TYPE_F16, GGML_TYPE_F16, 8) ==
                     LLAMA_SPILLED_KV_CPU_ATTN_FLOOR_BYTES, "slow PCIe clamps to 1 MiB floor") && ok;
    }

    // 4. Balanced RTX 5090 / 3090 break-even and cpu_fixed_us halving + [50, 400] us clamp
    {
        // h2d=24, dram=80, F16 GQA=8 -> eff=0.75, cpu_kv=60; sync=100 us -> 100e3 * 24 * 60 / 36 = 4,000,000 B
        llm_spilled_kv_cpu_decode_costs balanced{ 24.0, 0.0, 80.0, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_is_adaptive(balanced), "balanced costs adaptive") && ok;
        const size_t mb_5090 = llm_spilled_kv_cpu_decode_min_bytes(balanced, GGML_TYPE_F16, GGML_TYPE_F16, 8);
        ok = require(mb_5090 >= 4000000 && mb_5090 <= 4000002, "RTX 5090 balanced break-even ~4.0 MB") && ok;

        // Same rate for F32, BF16, Q8_0
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(balanced, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 8) == mb_5090,
            "Q8_0 matches F16 byte-native efficiency") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(balanced, GGML_TYPE_BF16, GGML_TYPE_F32, 4) == mb_5090,
            "BF16/F32 match F16 byte-native efficiency") && ok;

        // RTX 3090 style: h2d=12, dram=50 -> cpu_kv=37.5; 100e3 * 12 * 37.5 / 25.5 = 1,764,706 B
        llm_spilled_kv_cpu_decode_costs rtx3090{ 12.0, 0.0, 50.0, 0.0 };
        const size_t mb_3090 = llm_spilled_kv_cpu_decode_min_bytes(rtx3090, GGML_TYPE_F16, GGML_TYPE_F16, 8);
        ok = require(mb_3090 >= 1764705 && mb_3090 <= 1764707, "RTX 3090 balanced break-even ~1.76 MB") && ok;

        // cpu_fixed_us halving and [50, 400] us clamp
        llm_spilled_kv_cpu_decode_costs low_fixed{ 24.0, 0.0, 80.0, 40.0 };   // 20 -> clamped to 50 us (~2 MB)
        llm_spilled_kv_cpu_decode_costs mid_fixed{ 24.0, 0.0, 80.0, 300.0 };  // 150 us (~6 MB)
        llm_spilled_kv_cpu_decode_costs high_fixed{ 24.0, 0.0, 80.0, 2000.0 }; // 1000 -> clamped to 400 us (~16 MB)
        llm_spilled_kv_cpu_decode_costs nan_fixed{ 24.0, 0.0, 80.0, qnan };   // falls back to 100 us
        const size_t mb_low  = llm_spilled_kv_cpu_decode_min_bytes(low_fixed,  GGML_TYPE_F16, GGML_TYPE_F16, 8);
        const size_t mb_mid  = llm_spilled_kv_cpu_decode_min_bytes(mid_fixed,  GGML_TYPE_F16, GGML_TYPE_F16, 8);
        const size_t mb_high = llm_spilled_kv_cpu_decode_min_bytes(high_fixed, GGML_TYPE_F16, GGML_TYPE_F16, 8);
        ok = require(mb_low  >= 2000000  && mb_low  <= 2000002,  "cpu_fixed_us lower clamp 50 us") && ok;
        ok = require(mb_mid  >= 6000000  && mb_mid  <= 6000002,  "cpu_fixed_us halved 150 us") && ok;
        ok = require(mb_high >= 16000000 && mb_high <= 16000002, "cpu_fixed_us upper clamp 400 us") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(nan_fixed, GGML_TYPE_F16, GGML_TYPE_F16, 8) == mb_5090,
            "non-finite cpu_fixed_us falls back to 100 us prior") && ok;
    }

    // 5. Fast PCIe 5.0 + slow DRAM and exact equality return SIZE_MAX
    {
        llm_spilled_kv_cpu_decode_costs pcie5_slow_dram{ 55.0, 0.0, 32.0, 0.0 };
        llm_spilled_kv_cpu_decode_costs tie{ 24.0, 0.0, 32.0, 0.0 }; // 32 * 0.75 == 24
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(pcie5_slow_dram, GGML_TYPE_F16, GGML_TYPE_F16, 8) == SIZE_MAX,
            "PCIe 5.0 + slow DRAM returns SIZE_MAX") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(tie, GGML_TYPE_F16, GGML_TYPE_F16, 8) == SIZE_MAX,
            "equal effective CPU and H2D bandwidth returns SIZE_MAX") && ok;
    }

    // 6. Narrow bandwidth margin raises break-even threshold substantially
    {
        // h2d=28, dram=40 -> cpu_kv=30; 100e3 * 28 * 30 / 2 = 42,000,000 B
        llm_spilled_kv_cpu_decode_costs narrow{ 28.0, 0.0, 40.0, 0.0 };
        const size_t mb_narrow = llm_spilled_kv_cpu_decode_min_bytes(narrow, GGML_TYPE_F16, GGML_TYPE_F16, 8);
        ok = require(mb_narrow >= 42000000 && mb_narrow <= 42000002, "narrow bandwidth margin ~42 MB") && ok;
    }

    // 7. GQA <= 8 vs 9..16 and sub-byte vs byte-native/Q8_0 (including mixed K/V)
    {
        llm_spilled_kv_cpu_decode_costs c_gqa{ 24.0, 0.0, 40.0, 0.0 }; // F16 gqa<=8: 30 > 24; gqa>8: 22 <= 24
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(c_gqa, GGML_TYPE_F16, GGML_TYPE_F16, 8) < SIZE_MAX,
            "F16 GQA=8 beats link at dram=40 link=24") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(c_gqa, GGML_TYPE_F16, GGML_TYPE_F16, 9) == SIZE_MAX,
            "F16 GQA=9 uses lower 0.55 efficiency -> SIZE_MAX") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(c_gqa, GGML_TYPE_F16, GGML_TYPE_F16, 16) == SIZE_MAX,
            "F16 GQA=16 uses lower 0.55 efficiency -> SIZE_MAX") && ok;

        llm_spilled_kv_cpu_decode_costs c_sub{ 24.0, 0.0, 45.0, 0.0 }; // F16: 33.75; Q4_0: 27.0
        const size_t t_f16 = llm_spilled_kv_cpu_decode_min_bytes(c_sub, GGML_TYPE_F16,  GGML_TYPE_F16,  8);
        const size_t t_q4  = llm_spilled_kv_cpu_decode_min_bytes(c_sub, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 8);
        const size_t t_q41 = llm_spilled_kv_cpu_decode_min_bytes(c_sub, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, 8);
        const size_t t_mix = llm_spilled_kv_cpu_decode_min_bytes(c_sub, GGML_TYPE_F16,  GGML_TYPE_Q5_1, 8);
        ok = require(t_f16 < t_q4 && t_q4 < SIZE_MAX, "sub-byte Q4_0 threshold exceeds F16") && ok;
        ok = require(t_q41 == t_q4 && t_mix == t_q4, "mixed K/V uses more conservative sub-byte efficiency") && ok;

        // Sub-byte GQA=12 (eff=0.45): dram=55 -> 24.75 > 24; dram=50 -> 22.5 <= 24
        ok = require(llm_spilled_kv_cpu_decode_min_bytes({ 24.0, 0.0, 55.0, 0.0 }, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 12) < SIZE_MAX,
            "Q4_0 GQA=12 eff=0.45 beats link=24 at dram=55") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes({ 24.0, 0.0, 50.0, 0.0 }, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 12) == SIZE_MAX,
            "Q4_0 GQA=12 eff=0.45 loses to link=24 at dram=50") && ok;
    }

    // 8. prefer_pageable selection and fallback
    {
        llm_spilled_kv_cpu_decode_costs both{ 55.0, 12.0, 40.0, 0.0 }; // pinned loses (30<=55), pageable wins (30>12)
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(both, GGML_TYPE_F16, GGML_TYPE_F16, 8, false) == SIZE_MAX,
            "pinned link_gbps used when prefer_pageable=false") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(both, GGML_TYPE_F16, GGML_TYPE_F16, 8, true) == 2000000,
            "pageable_gbps used when prefer_pageable=true (100e3*12*30/18=2e6)") && ok;

        llm_spilled_kv_cpu_decode_costs no_page{ 24.0, 0.0, 80.0, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(no_page, GGML_TYPE_F16, GGML_TYPE_F16, 8, true) ==
                     llm_spilled_kv_cpu_decode_min_bytes(no_page, GGML_TYPE_F16, GGML_TYPE_F16, 8, false),
            "prefer_pageable falls back to link_gbps when pageable_gbps=0") && ok;

        llm_spilled_kv_cpu_decode_costs page_only_h2d{ 0.0, 12.0, 40.0, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_is_adaptive(page_only_h2d), "pageable_gbps + dram_gbps is adaptive") && ok;
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(page_only_h2d, GGML_TYPE_F16, GGML_TYPE_F16, 8, false) == 2000000,
            "falls back to pageable_gbps when link_gbps=0") && ok;
    }

    // 9. Overflow guard on extreme magnitudes
    {
        llm_spilled_kv_cpu_decode_costs huge{ 1e300, 0.0, 2e300, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(huge, GGML_TYPE_F16, GGML_TYPE_F16, 8) == SIZE_MAX,
            "extreme bandwidth overflow safely returns SIZE_MAX") && ok;
        llm_spilled_kv_cpu_decode_costs tiny_h2d{ 1.0, 0.0, 1e300, 0.0 };
        ok = require(llm_spilled_kv_cpu_decode_min_bytes(tiny_h2d, GGML_TYPE_F16, GGML_TYPE_F16, 8) ==
                     LLAMA_SPILLED_KV_CPU_ATTN_FLOOR_BYTES,
            "extreme CPU>>H2D clamps safely to 1 MiB floor") && ok;
    }

    // 10. Integration with llm_spilled_kv_should_use_cpu_decode
    {
        fake_gpu discrete_gpu;
        discrete_gpu.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU);
        ggml_backend_t backends[2] = { &discrete_gpu.backend, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 128, false, false);

        ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
        const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2;
        ggml_tensor * q_dec  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 1, 1);
        ggml_tensor * k_4m   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, 2048, 1); // 4 MiB (4,194,304 B)
        ggml_tensor * v_4m   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, 2048, 1);
        ggml_tensor * k_1p5m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, 768,  1); // 1.5 MiB (< 2 MiB, > 1 MiB)
        ggml_tensor * v_1p5m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, 768,  1);

        ggml_backend_buffer_t host_buf = ggml_backend_alloc_buffer(cpu, 16ULL * 1024 * 1024);
        ggml_backend_buffer_set_usage(host_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);
        k_4m->buffer = v_4m->buffer = k_1p5m->buffer = v_1p5m->buffer = host_buf;

        const llm_spilled_kv_cpu_decode_costs cpu_wins{ 24.0, 0.0, 80.0, 0.0 };
        const llm_spilled_kv_cpu_decode_costs gpu_wins{ 55.0, 0.0, 32.0, 0.0 };
        const llm_spilled_kv_cpu_decode_costs slow_pcie{ 3.0, 0.0, 80.0, 0.0 };
        const llm_spilled_kv_cpu_decode_costs narrow{ 28.0, 0.0, 40.0, 0.0 };
        const llm_spilled_kv_cpu_decode_costs page_wins{ 55.0, 12.0, 40.0, 0.0 };

        ok = require(llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &cpu_wins),
            "adaptive CPU-wins routes 4 MiB decode to CPU") && ok;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &gpu_wins),
            "adaptive GPU-wins keeps 4 MiB decode on GPU") && ok;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_1p5m, v_1p5m, nullptr, nullptr, 0, false),
            "default 2 MiB keeps 1.5 MiB on GPU") && ok;
        ok = require(llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_1p5m, v_1p5m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &slow_pcie),
            "slow PCIe 1 MiB floor eagerly routes 1.5 MiB to CPU") && ok;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &narrow),
            "narrow bandwidth margin (~42 MB) keeps 4 MiB on GPU") && ok;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &page_wins, false),
            "pinned rate keeps 4 MiB on GPU when prefer_pageable=false") && ok;
        ok = require(llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &page_wins, true),
            "slower pageable rate routes 4 MiB to CPU when prefer_pageable=true") && ok;

        // Pinned runtime override applies strictly to pinned (prefer_pageable=false) layers
        // >= min_bytes and never redirects unpinned/pageable layers (e.g. Tier-3 cached mmap).
        llm_spilled_kv_cpu_decode_costs force_gpu_empty{};
        force_gpu_empty.pinned_override = LLM_SPILLED_KV_ROUTE_FORCE_GPU;
        bool eligible = false;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &force_gpu_empty, false, &eligible),
            "FORCE_GPU routes pinned 4 MiB decode to GPU even with empty place.costs") && ok;
        ok = require(eligible, "pinned 4 MiB decode reports out_pinned_eligible=true") && ok;

        eligible = true;
        ok = require(llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &force_gpu_empty, true, &eligible),
            "FORCE_GPU does not redirect unpinned/pageable 4 MiB decode away from CPU") && ok;
        ok = require(!eligible, "pageable 4 MiB decode reports out_pinned_eligible=false") && ok;

        llm_spilled_kv_cpu_decode_costs force_cpu_gpu_wins = gpu_wins;
        force_cpu_gpu_wins.pinned_override = LLM_SPILLED_KV_ROUTE_FORCE_CPU;
        eligible = false;
        ok = require(llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_4m, v_4m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &force_cpu_gpu_wins, false, &eligible),
            "FORCE_CPU overrides GPU-wins costs for pinned 4 MiB decode") && ok;
        ok = require(eligible, "FORCE_CPU pinned 4 MiB reports out_pinned_eligible=true") && ok;

        eligible = true;
        ok = require(!llm_spilled_kv_should_use_cpu_decode(
            sched, cpu, q_dec, k_1p5m, v_1p5m, nullptr, nullptr, 0, false, nullptr,
            LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, &force_cpu_gpu_wins, false, &eligible),
            "FORCE_CPU respects min_bytes threshold (1.5 MiB stays on GPU)") && ok;
        ok = require(!eligible, "below-min_bytes pinned layer reports out_pinned_eligible=false") && ok;

        ggml_backend_buffer_free(host_buf);
        ggml_free(ctx);
        ggml_backend_sched_free(sched);
    }

    return ok;
}

bool test_pinned_tuner_state_machine() {
    bool ok = true;
    constexpr int K = llm_spilled_kv_pinned_tuner::k_samples; // 7
    const size_t mb255 = size_t(255) << 20;
    const size_t mb257 = size_t(257) << 20;
    constexpr int64_t k_sec = 1000LL * 1000;

    // 0. Exact 2*U Mann-Whitney calculations (7-vs-7, ties split half, outlier tolerance).
    {
        const int64_t fast[K] = { 19000, 19050, 19100, 19150, 19200, 19250, 19300 };
        const int64_t slow[K] = { 22000, 22050, 22100, 22150, 22200, 22250, 22300 };
        const int64_t tied[K] = { 20000, 20000, 20000, 20000, 20000, 20000, 20000 };
        ok = require(llm_spilled_kv_pinned_tuner::mann_whitney_u2(fast, K, slow, K) == 0,
            "MW U2=0 for separated arms") && ok;
        ok = require(llm_spilled_kv_pinned_tuner::mann_whitney_u2(slow, K, fast, K) == 2 * K * K,
            "MW U2=98 for reversed arms") && ok;
        ok = require(llm_spilled_kv_pinned_tuner::mann_whitney_u2(tied, K, tied, K) == K * K,
            "MW U2=49 for identical tied arms") && ok;
        // Single extreme spike in alt strictly above all 7 base samples -> U=7 (u2=14 <= 26, still passes!).
        const int64_t alt_spk[K] = { 19000, 19050, 60000, 19100, 19150, 19200, 19250 };
        ok = require(llm_spilled_kv_pinned_tuner::mann_whitney_u2(alt_spk, K, slow, K) == 14,
            "MW U2=14 when 1 extreme alt spike exceeds all 7 base samples") && ok;
    }

    auto run_probe = [](llm_spilled_kv_pinned_tuner & t, int layers, size_t bytes,
                        bool base_cpu, const int64_t base_s[K], const int64_t alt_s[K],
                        int64_t now_us = 0) {
        llm_spilled_kv_pinned_tuner::step_event ev{};
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(layers, bytes, base_cpu, nullptr, now_us);
            t.record_sample(base_s[0] + 5000, now_us);
        }
        for (int i = 0; i < K; ++i) {
            t.prepare_step(layers, bytes, base_cpu, nullptr, now_us);
            t.record_sample(base_s[i], now_us);
        }
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
            t.prepare_step(layers, bytes, !base_cpu, nullptr, now_us);
            t.record_sample(alt_s[0] + 5000, now_us);
        }
        for (int i = 0; i < K; ++i) {
            t.prepare_step(layers, bytes, !base_cpu, nullptr, now_us);
            ev = t.record_sample(alt_s[i], now_us);
            if (ev.decided) {
                break;
            }
        }
        return ev;
    };

    // 1. GPU wins clearly over CPU baseline even with an extreme alt spike exceeding all 7 base samples (U=7 <= 13).
    {
        llm_spilled_kv_pinned_tuner t;
        llm_spilled_kv_pinned_tuner::step_event ev{};
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            ok = require(t.prepare_step(9, mb255, /*step_pinned_on_cpu=*/true), "tuner arms base warmup") && ok;
            ev = t.record_sample(30000); // warmup ignored
            ok = require(!ev.override_changed && !ev.decided, "warmup does not decide") && ok;
        }

        const int64_t cpu_samples[K] = { 22300, 55000, 22400, 22600, 22200, 22500, 22100 }; // median 22400
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, true), "base sample armed") && ok;
            ev = t.record_sample(cpu_samples[i]);
            if (i < K - 1) {
                ok = require(!ev.override_changed && !ev.decided, "mid base sample stays AUTO") && ok;
            }
        }
        ok = require(ev.override_changed && !ev.decided &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU,
            "after 7 base samples flips to FORCE_GPU") && ok;

        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
            ok = require(t.prepare_step(9, mb255, false), "alt warmup armed") && ok;
            ev = t.record_sample(24000);
            ok = require(!ev.override_changed && !ev.decided, "alt warmup does not decide") && ok;
        }
        // 7 alt samples with a 60ms spike above base's 55ms spike (median 19050, U=7 -> u2=14 <= 26).
        const int64_t gpu_samples[K] = { 19100, 18900, 60000, 19000, 19050, 18950, 19150 };
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, false), "alt sample armed") && ok;
            ev = t.record_sample(gpu_samples[i]);
        }
        ok = require(ev.decided && !ev.override_changed && !ev.winner_is_cpu && !ev.early_abort &&
            ev.base_med_us == 22400 && ev.alt_med_us == 19050 && ev.mw_u2 == 14 &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU,
            "GPU wins at U=7 (u2=14) despite larger alt spike and stays locked") && ok;

        // invalidate_if_probing() must preserve an already-decided winner across between-request resets.
        ok = require(!t.invalidate_if_probing() && t.is_decided() &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU && t.n_loser == K &&
            t.loser_med_us == 22400,
            "invalidate_if_probing preserves decided winner and loser baseline") && ok;

        // Crossing 256 MiB power-of-two boundary must NOT spuriously re-probe (requires 2x shift).
        bool reset_ov = false;
        ok = require(!t.prepare_step(9, mb257, false, &reset_ov) && !reset_ov && t.is_decided(),
            "255 -> 257 MiB stays decided without re-probing") && ok;

        // 2x bytes shift resets override back to AUTO and requests flip.
        ok = require(!t.prepare_step(9, mb255 * 2, false, &reset_ov) && reset_ov &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "2x bytes shift resets decided GPU override to AUTO") && ok;
    }

    // 2. Distribution-free Mann-Whitney U gating (exact 7-vs-7 critical boundary U<=13 vs U=14):
    //    noisy -4.8% overlap rejected in both directions; tight -2.2% separation accepted symmetrically.
    {
        // Noisy overlapping distributions: median drops 23100 -> 22000 (-4.8%), but U=21 (u2=42 > 26).
        const int64_t noisy_base[K] = { 18500, 19800, 21200, 23100, 25000, 26800, 28500 };
        const int64_t noisy_alt[K]  = { 18200, 19400, 20800, 22000, 24400, 26200, 27900 };

        llm_spilled_kv_pinned_tuner t_cg;
        auto ev_cg = run_probe(t_cg, 2, size_t(56) << 20, /*base_cpu=*/true, noisy_base, noisy_alt);
        ok = require(ev_cg.decided && ev_cg.override_changed && ev_cg.winner_is_cpu &&
            ev_cg.mw_u2 == 42 && t_cg.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "noisy overlapping -4.8% CPU->GPU rejected by Mann-Whitney U") && ok;

        llm_spilled_kv_pinned_tuner t_gc;
        auto ev_gc = run_probe(t_gc, 2, size_t(56) << 20, /*base_cpu=*/false, noisy_base, noisy_alt);
        ok = require(ev_gc.decided && ev_gc.override_changed && !ev_gc.winner_is_cpu &&
            ev_gc.mw_u2 == 42 && t_gc.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "noisy overlapping -4.8% GPU->CPU rejected by Mann-Whitney U") && ok;

        // Identical medians / ties rejected (U=24.5, u2=49).
        const int64_t flat[K] = { 20000, 20000, 20000, 20000, 20000, 20000, 20000 };
        llm_spilled_kv_pinned_tuner t_tie;
        auto ev_tie = run_probe(t_tie, 4, size_t(64) << 20, true, flat, flat);
        ok = require(ev_tie.decided && ev_tie.override_changed && ev_tie.winner_is_cpu &&
            ev_tie.mw_u2 == 49,
            "tied samples revert to baseline AUTO") && ok;

        // Exact critical boundary: U=13 (u2=26, p=8.25% < 10%) accepted; U=14 (u2=28, p=10.43% > 10%) rejected.
        const int64_t b_ref[K] = { 21000, 22000, 23000, 24000, 25000, 26000, 27000 };
        // Inversions vs b_ref: 0 + 0 + 0 + 0 + 2 + 5 + 6 = 13 (u2=26).
        const int64_t a_u13[K] = { 19000, 19500, 20000, 20500, 22500, 25500, 26500 };
        // Inversions vs b_ref: 0 + 0 + 0 + 0 + 2 + 5 + 7 = 14 (u2=28).
        const int64_t a_u14[K] = { 19000, 19500, 20000, 20500, 22500, 25500, 27500 };
        llm_spilled_kv_pinned_tuner t_u13;
        auto ev_u13 = run_probe(t_u13, 4, size_t(64) << 20, true, b_ref, a_u13);
        ok = require(ev_u13.decided && !ev_u13.override_changed && !ev_u13.winner_is_cpu &&
            ev_u13.mw_u2 == 26,
            "U=13 (u2=26, p=8.25% < 10%) accepted") && ok;

        llm_spilled_kv_pinned_tuner t_u14;
        auto ev_u14 = run_probe(t_u14, 4, size_t(64) << 20, true, b_ref, a_u14);
        ok = require(ev_u14.decided && ev_u14.override_changed && ev_u14.winner_is_cpu &&
            ev_u14.mw_u2 == 28,
            "U=14 (u2=28, p=10.43% > 10%) rejected") && ok;

        // Tight repeatable -2.2% win (U=0, p=0.03%) accepted symmetrically in both directions.
        const int64_t tight_base[K] = { 22680, 22700, 22720, 22740, 22760, 22780, 22800 };
        const int64_t tight_alt[K]  = { 22180, 22200, 22220, 22240, 22260, 22280, 22300 };
        llm_spilled_kv_pinned_tuner t_tcg;
        auto ev_tcg = run_probe(t_tcg, 2, size_t(56) << 20, true, tight_base, tight_alt);
        ok = require(ev_tcg.decided && !ev_tcg.override_changed && !ev_tcg.winner_is_cpu &&
            ev_tcg.mw_u2 == 0 && t_tcg.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU,
            "tight repeatable -2.2% CPU->GPU accepted at U=0") && ok;

        llm_spilled_kv_pinned_tuner t_tgc;
        auto ev_tgc = run_probe(t_tgc, 2, size_t(56) << 20, false, tight_base, tight_alt);
        ok = require(ev_tgc.decided && !ev_tgc.override_changed && ev_tgc.winner_is_cpu &&
            ev_tgc.mw_u2 == 0 && t_tgc.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_CPU,
            "tight repeatable -2.2% GPU->CPU accepted at U=0") && ok;
    }

    // 3. Slow alt arm (>=1.40x base on first 2 samples) early-aborts and uses 2-vs-7 U<=1 (p=5.56%) for inversion.
    {
        llm_spilled_kv_pinned_tuner t;
        const int64_t t0 = 100 * k_sec;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(4, size_t(64) << 20, true, nullptr, t0);
            t.record_sample(20000, t0);
        }
        for (int i = 0; i < K; ++i) {
            t.prepare_step(4, size_t(64) << 20, true, nullptr, t0);
            t.record_sample(20000, t0);
        }
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
            t.prepare_step(4, size_t(64) << 20, false, nullptr, t0);
            t.record_sample(32000, t0);
        }
        t.prepare_step(4, size_t(64) << 20, false, nullptr, t0);
        auto ev1 = t.record_sample(30000, t0); // 1.50x
        ok = require(!ev1.decided, "single slow alt sample waits for confirmation") && ok;
        t.prepare_step(4, size_t(64) << 20, false, nullptr, t0);
        auto ev2 = t.record_sample(29000, t0); // 1.45x
        ok = require(ev2.decided && ev2.early_abort && ev2.override_changed && ev2.winner_is_cpu &&
            ev2.mw_u2 == -1 && t.n_loser == 2 && t.loser_med_us == 29500 &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "two >=1.40x slow alt samples trigger early abort and store 2 loser samples") && ok;

        // loser = {30000, 29000}. 1 element between 29000 and 30000 -> U=1 (u2=2 <= 2, accepted);
        // 1 element < 29000 -> U=2 (u2=4 > 2, p=11.1% > 10%, rejected).
        const int64_t mon_u1[K] = { 29500, 31000, 31500, 32000, 32500, 33000, 34000 };
        const int64_t mon_u2[K] = { 28500, 31000, 31500, 32000, 32500, 33000, 34000 };
        ok = require(t.is_inverted(mon_u1, 32000), "2-vs-7 early-abort inversion accepts U=1 (u2=2, p=5.56%)") && ok;
        ok = require(!t.is_inverted(mon_u2, 32000), "2-vs-7 early-abort inversion rejects U=2 (u2=4, p=11.1%)") && ok;
    }

    // 4. Two-window inversion re-probe: cooldown gating, transient blip suppression (zero flip),
    //    thermal PL1 droop recovery (CPU -> GPU), and symmetric reverse recovery (GPU -> CPU).
    {
        llm_spilled_kv_pinned_tuner t;
        const int64_t t0 = 1000 * k_sec;
        const int64_t cool_cpu[K] = { 16950, 17000, 17050, 17100, 17150, 17200, 17250 };
        const int64_t gpu_r1[K]   = { 19650, 19700, 19800, 19880, 19920, 20000, 20050 };
        auto ev = run_probe(t, 9, mb255, /*base_cpu=*/true, cool_cpu, gpu_r1, t0);
        ok = require(ev.decided && ev.winner_is_cpu && ev.override_changed &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO && t.loser_med_us == 19880,
            "cool CPU wins initial probe over GPU") && ok;

        // Before 10s cooldown expires, stride finishes -> needs_timestamp() -> does NOT arm monitor.
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_monitor_stride; ++i) {
            ok = require(!t.needs_timestamp() && !t.prepare_step(9, mb255, true),
                "idle stride skips clock and sampling") && ok;
        }
        ok = require(t.needs_timestamp(), "needs_timestamp asserted at stride boundary") && ok;
        ok = require(!t.prepare_step(9, mb255, true, nullptr, t0 + 5 * k_sec),
            "monitor blocked before cooldown") && ok;

        // Cross-request reset skips k_warmup_base (3) tokens before sampling monitor window.
        ok = require(!t.invalidate_if_probing(), "between-request reset keeps decided CPU") && ok;
        const int64_t t1 = t0 + 11 * k_sec;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            ok = require(!t.prepare_step(9, mb255, true, nullptr, t1),
                "post-prefill monitor skips warmup steps") && ok;
        }
        ok = require(t.needs_timestamp(), "monitor checks clock right after post-prefill warmup") && ok;

        // Transient blip: window 1 slow (24ms) triggers confirmation, invalidate_if_probing keeps decided.
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, true, nullptr, t1), "window 1 monitor armed") && ok;
            auto mev = t.record_sample(24000 + i * 50, t1);
            ok = require(!mev.override_changed && !mev.reprobe_started && !mev.decided,
                "window 1 does not flip arm") && ok;
        }
        ok = require(t.reprobing && !t.in_alt_arm(), "window 1 enters pre-flip confirmation") && ok;
        ok = require(!t.invalidate_if_probing() && t.is_decided() && !t.reprobing &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "invalidate_if_probing during confirmation preserves decided winner") && ok;

        // Re-trigger blip window 1, then recover in window 2 -> cancels cleanly with zero flip.
        const int64_t t2 = t1 + 1 * k_sec;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(9, mb255, true, nullptr, t2);
        }
        for (int i = 0; i < K; ++i) {
            t.prepare_step(9, mb255, true, nullptr, t2);
            t.record_sample(24000 + i * 50, t2);
        }
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, true, nullptr, t2), "confirmation window armed") && ok;
            auto cev = t.record_sample(17200 + i * 40, t2);
            ok = require(!cev.override_changed && !cev.reprobe_started && !cev.decided,
                "recovered window 2 cancels without flipping") && ok;
        }
        ok = require(t.is_decided() && !t.reprobing &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO &&
            t.reprobe_backoff_us == llm_spilled_kv_pinned_tuner::k_reprobe_min_cooldown_us,
            "transient blip leaves winner locked without doubling backoff") && ok;

        // Sustained PL1 thermal droop: CPU stays at ~21.7 ms (> GPU 19.88 ms) across both windows -> switches to GPU!
        const int64_t t3 = t2 + 12 * k_sec;
        t.reset_monitor_window();
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(9, mb255, true, nullptr, t3);
        }
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, true, nullptr, t3), "droop window 1 armed") && ok;
            t.record_sample(21600 + i * 50, t3);
        }
        llm_spilled_kv_pinned_tuner::step_event start_ev{};
        for (int i = 0; i < K; ++i) {
            ok = require(t.prepare_step(9, mb255, true, nullptr, t3), "droop window 2 armed") && ok;
            start_ev = t.record_sample(21700 + i * 50, t3);
        }
        ok = require(start_ev.reprobe_started && start_ev.reprobe && start_ev.override_changed &&
            start_ev.mw_u2 == 0 && t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU,
            "sustained inversion triggers re-probe flip to FORCE_GPU") && ok;

        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
            t.prepare_step(9, mb255, false, nullptr, t3);
            t.record_sample(19500, t3);
        }
        llm_spilled_kv_pinned_tuner::step_event rev{};
        for (int i = 0; i < K; ++i) {
            t.prepare_step(9, mb255, false, nullptr, t3);
            rev = t.record_sample(18900 + i * 40, t3);
        }
        ok = require(rev.decided && rev.reprobe && !rev.override_changed && !rev.winner_is_cpu &&
            rev.mw_u2 == 0 && t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_GPU &&
            t.loser_med_us == 21850 &&
            t.reprobe_backoff_us == llm_spilled_kv_pinned_tuner::k_reprobe_min_cooldown_us,
            "re-probe switches winner to GPU and updates loser baseline to throttled CPU") && ok;

        // Reverse inversion (GPU slows to ~28 ms > stored CPU 21.85 ms): flips back to AUTO (CPU)!
        const int64_t t4 = t3 + 12 * k_sec;
        t.reset_monitor_window();
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(9, mb255, false, nullptr, t4);
        }
        for (int i = 0; i < 2 * K; ++i) {
            t.prepare_step(9, mb255, false, nullptr, t4);
            start_ev = t.record_sample(28000 + i * 30, t4);
        }
        ok = require(start_ev.reprobe_started && start_ev.override_changed &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "reverse GPU->CPU inversion probes AUTO directly") && ok;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
            t.prepare_step(9, mb255, true, nullptr, t4);
            t.record_sample(22000, t4);
        }
        for (int i = 0; i < K; ++i) {
            t.prepare_step(9, mb255, true, nullptr, t4);
            rev = t.record_sample(21400 + i * 40, t4);
        }
        ok = require(rev.decided && rev.reprobe && !rev.override_changed && rev.winner_is_cpu &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "reverse re-probe restores CPU AUTO cleanly") && ok;
    }

    // 5. Same-winner re-probe under context growth updates loser_med_us and backs off 10s->20s->40s->60s.
    {
        llm_spilled_kv_pinned_tuner t;
        int64_t now = 2000 * k_sec;
        const int64_t cpu0[K] = { 16950, 17000, 17050, 17100, 17150, 17200, 17250 };
        const int64_t gpu0[K] = { 19600, 19700, 19800, 19900, 20000, 20100, 20200 };
        run_probe(t, 9, mb255, true, cpu0, gpu0, now);

        const int64_t expected_backoff_s[3] = { 20, 40, 60 };
        for (int round = 0; round < 3; ++round) {
            const int64_t step_cpu = 21500 + round * 5000;
            const int64_t step_gpu = step_cpu + 3000;
            now += t.reprobe_backoff_us + k_sec;
            t.reset_monitor_window();
            for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
                t.prepare_step(9, mb255, true, nullptr, now);
            }
            for (int i = 0; i < 2 * K; ++i) {
                t.prepare_step(9, mb255, true, nullptr, now);
                t.record_sample(step_cpu + (i % K) * 20, now);
            }
            for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_alt; ++i) {
                t.prepare_step(9, mb255, false, nullptr, now);
                t.record_sample(step_gpu, now);
            }
            llm_spilled_kv_pinned_tuner::step_event ev{};
            for (int i = 0; i < K; ++i) {
                t.prepare_step(9, mb255, false, nullptr, now);
                ev = t.record_sample(step_gpu + i * 20, now);
            }
            ok = require(ev.decided && ev.reprobe && ev.winner_is_cpu && ev.override_changed &&
                t.loser_med_us == step_gpu + 60 &&
                t.reprobe_backoff_us == expected_backoff_s[round] * k_sec,
                "same-winner re-probe updates loser baseline and backs off exponentially") && ok;
        }
    }

    // 6. Ineffective alt override and abort_alt_to_base lock baseline and disable future re-probes;
    //    invalidate_if_probing resets an in-progress alt probe.
    {
        llm_spilled_kv_pinned_tuner t;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(2, size_t(32) << 20, false); t.record_sample(15000);
        }
        for (int i = 0; i < K; ++i) { t.prepare_step(2, size_t(32) << 20, false); t.record_sample(15000); }
        ok = require(t.active_override() == LLM_SPILLED_KV_ROUTE_FORCE_CPU, "GPU baseline probes FORCE_CPU") && ok;
        bool reset_ov = false;
        ok = require(!t.prepare_step(2, size_t(32) << 20, /*still on GPU*/false, &reset_ov) &&
            reset_ov && t.is_decided() && !t.can_reprobe &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "ineffective alt flip locks baseline AUTO and disables re-probe") && ok;
    }
    {
        llm_spilled_kv_pinned_tuner t;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(9, mb255, true); t.record_sample(22000);
        }
        for (int i = 0; i < K; ++i) { t.prepare_step(9, mb255, true); t.record_sample(22000); }
        ok = require(t.in_alt_arm() && t.invalidate_if_probing() && !t.is_decided() &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "invalidate_if_probing resets in-progress alt probe") && ok;
    }
    {
        llm_spilled_kv_pinned_tuner t;
        for (int i = 0; i < llm_spilled_kv_pinned_tuner::k_warmup_base; ++i) {
            t.prepare_step(9, mb255, true); t.record_sample(22000);
        }
        for (int i = 0; i < K; ++i) { t.prepare_step(9, mb255, true); t.record_sample(22000); }
        ok = require(t.in_alt_arm() && t.abort_alt_to_base() && t.is_decided() && !t.can_reprobe &&
            t.active_override() == LLM_SPILLED_KV_ROUTE_AUTO,
            "abort_alt_to_base reverts to AUTO, locks decided, and disables re-probe") && ok;
    }

    return ok;
}

bool test_tier2_vs_tier3_direct_stream_routing(ggml_backend_t cpu) {
    bool ok = true;
    fake_gpu gpu_stream;
    gpu_stream.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU, /*enable_kv_stream=*/ true);
    fake_gpu gpu_plain;
    gpu_plain.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU, /*enable_kv_stream=*/ false);

    ggml_backend_t s_backends[2] = { &gpu_stream.backend, cpu };
    ggml_backend_t p_backends[2] = { &gpu_plain.backend,  cpu };
    ggml_backend_sched_t s_sched = ggml_backend_sched_new(s_backends, nullptr, 2, 128, false, false);
    ggml_backend_sched_t p_sched = ggml_backend_sched_new(p_backends, nullptr, 2, 128, false, false);

    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 32, nullptr, true });
    const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2, n_kv = 2048; // 4 MiB K+V
    ggml_tensor * q_dec   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, n_head, 1, 1);
    ggml_tensor * k_host  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_host  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_tensor * k_ssd   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_ssd   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);

    ggml_context * hctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * hk = ggml_new_tensor_4d(hctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * hv = ggml_new_tensor_4d(hctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_backend_buffer_t tier2_buf = ggml_backend_alloc_ctx_tensors(hctx, cpu);
    ggml_backend_buffer_set_usage(tier2_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    ggml_context * sctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    ggml_tensor * sk = ggml_new_tensor_4d(sctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * sv = ggml_new_tensor_4d(sctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_backend_buffer_t tier3_buf = ggml_backend_alloc_ctx_tensors(sctx, cpu);
    ggml_backend_buffer_set_usage(tier3_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    k_host->buffer = tier2_buf; k_host->data = hk->data;
    v_host->buffer = tier2_buf; v_host->data = hv->data;
    k_ssd->buffer  = tier3_buf; k_ssd->data  = sk->data;
    v_ssd->buffer  = tier3_buf; v_ssd->data  = sv->data;

    struct mock_reader_ctx {
        const uint8_t * base = nullptr;
        size_t          size = 0;
        bool            direct_io = true;
    } rctx{ static_cast<const uint8_t *>(ggml_backend_buffer_get_base(tier3_buf)),
            ggml_backend_buffer_get_size(tier3_buf), true };

    ggml_backend_kv_direct_reader reader{};
    reader.ctx = &rctx;
    reader.owns_range = [](void * c, const void * ptr, size_t nbytes) -> bool {
        auto * m = static_cast<mock_reader_ctx *>(c);
        const auto * p = static_cast<const uint8_t *>(ptr);
        return p >= m->base && nbytes <= m->size && size_t(p - m->base) <= m->size - nbytes;
    };
    reader.read_range = [](void *, const void * src, void * dst, size_t nbytes, bool) -> bool {
        std::memcpy(dst, src, nbytes);
        return true;
    };
    reader.is_direct_io = [](void * c, const void *, size_t) -> bool {
        return static_cast<mock_reader_ctx *>(c)->direct_io;
    };

    ggml_backend_sched_set_kv_direct_reader(s_sched, &reader);
    ggml_backend_sched_set_kv_direct_reader(p_sched, &reader);

    // Tier-2 Host RAM stays on CPU decode.
    ok = require(!ggml_backend_sched_kv_has_direct_stream(s_sched, k_host),
        "tier2 host tensor reports has_direct_stream=false") && ok;
    ok = require(llm_spilled_kv_should_use_cpu_decode(s_sched, cpu, q_dec, k_host, v_host, nullptr, nullptr, 0, false),
        "tier2 host tensor routes 1-token decode to CPU") && ok;

    // Tier-3 SSD with direct I/O + active kv_stream routes to GPU kv_stream (not CPU mmap).
    ok = require(ggml_backend_sched_kv_has_direct_stream(s_sched, k_ssd),
        "tier3 SSD tensor with direct I/O reports has_direct_stream=true") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(s_sched, cpu, q_dec, k_ssd, v_ssd, nullptr, nullptr, 0, false),
        "tier3 SSD direct-stream tensor stays on GPU kv_stream (not CPU mmap)") && ok;
    ok = require(!llm_spilled_kv_should_use_cpu_decode(s_sched, cpu, q_dec, k_host, v_ssd, nullptr, nullptr, 0, false),
        "mixed tier2 K + tier3 SSD V stays on GPU kv_stream") && ok;

    // GPU without kv_stream support reports has_direct_stream=false.
    ok = require(!ggml_backend_sched_kv_has_direct_stream(p_sched, k_ssd),
        "GPU without kv_stream reports has_direct_stream=false") && ok;
    ok = require(llm_spilled_kv_should_use_cpu_decode(p_sched, cpu, q_dec, k_ssd, v_ssd, nullptr, nullptr, 0, false),
        "GPU without kv_stream falls back to existing CPU decode policy") && ok;

    // tmpfs / non-direct-IO backing (is_direct_io=false) does not suppress CPU decode.
    rctx.direct_io = false;
    ok = require(!ggml_backend_sched_kv_has_direct_stream(s_sched, k_ssd),
        "non-direct-io (tmpfs) backing reports has_direct_stream=false") && ok;
    ok = require(llm_spilled_kv_should_use_cpu_decode(s_sched, cpu, q_dec, k_ssd, v_ssd, nullptr, nullptr, 0, false),
        "non-direct-io (tmpfs) backing keeps CPU decode enabled") && ok;

    ggml_backend_sched_set_kv_direct_reader(s_sched, nullptr);
    ggml_backend_sched_set_kv_direct_reader(p_sched, nullptr);
    ggml_backend_sched_free(s_sched);
    ggml_backend_sched_free(p_sched);
    ggml_backend_buffer_free(tier2_buf);
    ggml_backend_buffer_free(tier3_buf);
    ggml_free(hctx);
    ggml_free(sctx);
    ggml_free(ctx);
    return ok;
}

bool test_scheduler_end_to_end(
        ggml_backend_t cpu,
        ggml_backend_t gpu,
        bool expect_cpu_fa,
        const char * label,
        const llm_spilled_kv_cpu_decode_costs * costs = nullptr) {
    std::mt19937 rng(777);
    const int64_t DK = 256, DV = 256, n_head = 16, n_head_kv = 2, n_kv = 2048; // 4 MiB F16 KV
    const float scale = 1.0f / std::sqrt(static_cast<float>(DK));

    // Allocate spilled K, V in SSD_KV host buffer and GPU weights (wo) in GPU buffer.
    ggml_context * wctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * k_buf_t = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, DK, n_head_kv, n_kv, 1);
    ggml_tensor * v_buf_t = ggml_new_tensor_4d(wctx, GGML_TYPE_F16, DV, n_head_kv, n_kv, 1);
    ggml_backend_buffer_t kv_buf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
    ggml_backend_buffer_set_usage(kv_buf, GGML_BACKEND_BUFFER_USAGE_SSD_KV);

    ggml_context * gwctx = ggml_init({ ggml_tensor_overhead() * 16, nullptr, true });
    ggml_tensor * wq = ggml_new_tensor_2d(gwctx, GGML_TYPE_F32, DK, DK * n_head);
    ggml_tensor * wo = ggml_new_tensor_2d(gwctx, GGML_TYPE_F32, DV * n_head, DK);
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(gwctx, gpu);
    ggml_backend_buffer_set_usage(w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const std::vector<float> k_f32 = fill_tensor_quantized(k_buf_t, rng, 0.5f);
    const std::vector<float> v_f32 = fill_tensor_quantized(v_buf_t, rng, 0.5f);
    fill_tensor_quantized(wq, rng, 0.1f);
    fill_tensor_quantized(wo, rng, 0.1f);

    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 256, false, false);

    ggml_context * gctx = ggml_init({ ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true });
    ggml_tensor * x_inp   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, DK, 1);
    ggml_tensor * kq_mask = ggml_new_tensor_4d(gctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
    ggml_set_input(x_inp);
    ggml_set_input(kq_mask);

    ggml_tensor * q_proj = ggml_mul_mat(gctx, wq, x_inp);
    ggml_set_output(q_proj);
    ggml_tensor * q_pre  = ggml_reshape_4d(gctx, q_proj, DK, n_head, 1, 1);
    ggml_tensor * k_pre  = ggml_view_4d(gctx, k_buf_t, DK, n_head_kv, n_kv, 1, k_buf_t->nb[1], k_buf_t->nb[2], k_buf_t->nb[3], 0);
    ggml_tensor * v_pre  = ggml_view_4d(gctx, v_buf_t, DV, n_head_kv, n_kv, 1, v_buf_t->nb[1], v_buf_t->nb[2], v_buf_t->nb[3], 0);

    const bool route_cpu = llm_spilled_kv_should_use_cpu_decode(
        sched, cpu, q_pre, k_pre, v_pre, kq_mask, nullptr, 0, false, nullptr,
        LLAMA_SPILLED_KV_CPU_ATTN_MIN_BYTES, costs);

    ggml_tensor * q_p = ggml_permute(gctx, q_pre, 0, 2, 1, 3);
    ggml_tensor * k_p = ggml_permute(gctx, k_pre, 0, 2, 1, 3);
    ggml_tensor * v_p = ggml_permute(gctx, v_pre, 0, 2, 1, 3);

    ggml_tensor * fa = ggml_flash_attn_ext(gctx, q_p, k_p, v_p, kq_mask, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
    ggml_set_output(fa);
    const bool gpu_supports_fa = ggml_backend_supports_op(gpu, fa);
    if (route_cpu && ggml_backend_supports_op(cpu, fa)) {
        ggml_backend_sched_set_tensor_backend(sched, fa, cpu);
    } else if (gpu_supports_fa) {
        ggml_backend_sched_set_tensor_backend(sched, fa, gpu);
    }

    ggml_tensor * fa_2d = ggml_reshape_2d(gctx, fa, DV * n_head, 1);
    ggml_tensor * out   = ggml_mul_mat(gctx, wo, fa_2d);
    const bool gpu_supports_out = ggml_backend_supports_op(gpu, out);

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);

    bool ok = require(route_cpu == expect_cpu_fa, label);
    ok = require(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc_graph") && ok;
    if (ok) {
        ggml_backend_t fa_backend   = ggml_backend_sched_get_tensor_backend(sched, fa);
        ggml_backend_t mask_backend = ggml_backend_sched_get_tensor_backend(sched, kq_mask);
        ggml_backend_t out_backend  = ggml_backend_sched_get_tensor_backend(sched, out);
        // Paravirtual GPUs (e.g., virtualized Metal CI runners without simdgroup_mm) may report
        // supports_op == false for FLASH_ATTN_EXT or MUL_MAT and legitimately fall back to CPU.
        const bool effective_cpu_fa = expect_cpu_fa || !gpu_supports_fa;
        ok = require(fa_backend == (effective_cpu_fa ? cpu : gpu), "fa backend placement") && ok;
        ok = require(mask_backend == cpu, "kq_mask stays on CPU") && ok;
        ok = require(out_backend == (gpu_supports_out ? gpu : cpu), "downstream wo backend placement") && ok;
        if (expect_cpu_fa) {
            // Confirm fa directly reads the original SSD_KV tensors without GPU copy substitution.
            ok = require(ggml_backend_tensor_is_ssd_kv(fa->src[1]) && ggml_backend_tensor_is_ssd_kv(fa->src[2]),
                "CPU fa reads SSD_KV directly with zero PCIe H2D copy") && ok;
            ok = require(fa->src[3] == kq_mask, "CPU fa reads kq_mask directly with zero copy") && ok;
            ok = require(llm_spilled_kv_active_bytes_fa(fa) == static_cast<size_t>(n_kv * (k_pre->nb[2] + v_pre->nb[2])),
                "active bytes helper matches exact K+V footprint") && ok;
        }

        std::vector<float> x_vals(DK);
        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        for (float & xv : x_vals) {
            xv = xdist(rng);
        }
        ggml_backend_tensor_set(x_inp, x_vals.data(), 0, x_vals.size() * sizeof(float));

        std::vector<ggml_fp16_t> mask_vals(n_kv);
        for (int64_t ic = 0; ic < n_kv; ++ic) {
            mask_vals[static_cast<size_t>(ic)] = ggml_fp32_to_fp16(ic < n_kv - 64 ? 0.0f : -INFINITY);
        }
        ggml_backend_tensor_set(kq_mask, mask_vals.data(), 0, mask_vals.size() * sizeof(ggml_fp16_t));

        ggml_backend_cpu_set_n_threads(cpu, 4);
        ok = require(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS,
            "sched graph_compute succeeded") && ok;

        if (ok) {
            // Verify numerical parity of `fa` output against independent double-precision reference!
            std::vector<float> q_got(static_cast<size_t>(DK * n_head));
            std::vector<float> fa_got(static_cast<size_t>(DV * n_head));
            ggml_backend_tensor_get(q_proj, q_got.data(), 0, q_got.size() * sizeof(float));
            ggml_backend_tensor_get(fa, fa_got.data(), 0, fa_got.size() * sizeof(float));

            fa_case ref_tc = { label, GGML_TYPE_F16, GGML_TYPE_F16, DK, DV, n_head, n_head_kv, n_kv, 1, false, 0.0f, 0.0f, 4, 3.0e-3f };
            const std::vector<float> fa_ref = compute_fa_reference_f64(
                ref_tc, q_got, k_f32, v_f32, mask_vals, 1, nullptr, {}, {}, scale);

            float max_diff = 0.0f;
            for (size_t i = 0; i < fa_got.size(); ++i) {
                if (!std::isfinite(fa_got[i])) {
                    ok = false;
                    break;
                }
                max_diff = std::max(max_diff, std::fabs(fa_got[i] - fa_ref[i]));
            }
            if (!ok || max_diff > 3.0e-3f) {
                std::fprintf(stderr, "FAIL: [%s] sched fa max_diff=%.6g\n", label, double(max_diff));
                ok = false;
            }
        }
    }

    ggml_backend_sched_free(sched);
    ggml_free(gctx);
    ggml_backend_buffer_free(w_buf);
    ggml_free(gwctx);
    ggml_backend_buffer_free(kv_buf);
    ggml_free(wctx);
    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!require(cpu != nullptr, "cpu backend init")) {
        return 1;
    }

    bool ok = true;
    ok = test_cpu_fa_numerical_parity(cpu) && ok;
    ok = test_routing_policy(cpu) && ok;
    ok = test_adaptive_cost_gating(cpu) && ok;
    ok = test_pinned_tuner_state_machine() && ok;
    ok = test_tier2_vs_tier3_direct_stream_routing(cpu) && ok;

    const llm_spilled_kv_cpu_decode_costs costs_cpu_wins{ 24.0, 0.0, 80.0, 0.0 };
    const llm_spilled_kv_cpu_decode_costs costs_gpu_wins{ 55.0, 0.0, 32.0, 0.0 };

    {
        fake_gpu discrete_gpu;
        discrete_gpu.init(cpu, /*is_unified=*/ false, GGML_BACKEND_DEVICE_TYPE_GPU);
        ok = test_scheduler_end_to_end(cpu, &discrete_gpu.backend, /*expect_cpu_fa=*/ true,
            "fake_discrete_gpu_spilled_decode_cpu") && ok;
        ok = test_scheduler_end_to_end(cpu, &discrete_gpu.backend, /*expect_cpu_fa=*/ true,
            "fake_discrete_gpu_adaptive_cpu_wins", &costs_cpu_wins) && ok;
        ok = test_scheduler_end_to_end(cpu, &discrete_gpu.backend, /*expect_cpu_fa=*/ false,
            "fake_discrete_gpu_adaptive_gpu_wins", &costs_gpu_wins) && ok;

        fake_gpu unified_gpu;
        unified_gpu.init(cpu, /*is_unified=*/ true, GGML_BACKEND_DEVICE_TYPE_GPU);
        ok = test_scheduler_end_to_end(cpu, &unified_gpu.backend, /*expect_cpu_fa=*/ false,
            "fake_unified_gpu_spilled_decode_gpu") && ok;
    }

    // Exercise real hardware GPU backend when present (discrete -> CPU FA; unified -> GPU FA).
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        if (!gpu) {
            continue;
        }
        const bool is_unified = ssd::gpu::shares_host_memory(dev);
        std::string label = std::string("real_gpu_") + ggml_backend_dev_name(dev) + (is_unified ? "_unified" : "_discrete");
        ok = test_scheduler_end_to_end(cpu, gpu, /*expect_cpu_fa=*/ !is_unified, label.c_str()) && ok;
        if (!is_unified) {
            ok = test_scheduler_end_to_end(cpu, gpu, /*expect_cpu_fa=*/ true,
                (label + "_adaptive_cpu_wins").c_str(), &costs_cpu_wins) && ok;
            ok = test_scheduler_end_to_end(cpu, gpu, /*expect_cpu_fa=*/ false,
                (label + "_adaptive_gpu_wins").c_str(), &costs_gpu_wins) && ok;
        }
        ggml_backend_free(gpu);
        break;
    }

    ggml_backend_free(cpu);
    if (!ok) {
        std::fprintf(stderr, "test-spilled-kv-cpu-attn FAILED\n");
        return 1;
    }
    std::printf("test-spilled-kv-cpu-attn PASSED\n");
    return 0;
}
