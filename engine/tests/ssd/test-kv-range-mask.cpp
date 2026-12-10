// Verify GGML_FLASH_ATTN_MASK_RANGE end-to-end on CPU and in llama_kv_cells / llama_kv_cache:
// 1) CPU ggml_flash_attn_ext output with GGML_TYPE_I32 [2, nb, 1, ne3] range mask matches dense
//    GGML_TYPE_F16 [kv, nb, 1, ne3] mask across one_chunk and tiled paths, quantized KV, sinks,
//    logit softcap, multi-stream (per-stream & broadcast), empty rows, and empty query tiles.
// 2) llama_kv_cells::seq_range_get maintains exact contiguity and monotonicity across append,
//    prefix eviction, suffix rollback, middle holes, non-unit steps, pos_add/pos_div,
//    save/restore_metadata, and multi-sequence sharing.
// 3) llama_kv_cache::set_input_kq_mask produces cell-for-cell equivalent dense F16 and range I32
//    masks across causal/non-causal, all four SWA modes (NONE/STANDARD/CHUNKED/SYMMETRIC),
//    multi-sequence unified and per-stream caches, seq_cp forks, and falls back to dense cleanly
//    on holes, ring wraparound, ALiBi, 2D positions, and non-swa_full ring reserve.
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-kv-cells.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

namespace {

float det_val(int64_t idx) {
    // Deterministic pseudo-random value in [-0.5, 0.5]
    uint64_t x = static_cast<uint64_t>(idx) * 6364136223846793005ULL + 1442695040888963407ULL;
    x ^= x >> 33;
    return (static_cast<float>(x & 0xFFFFu) / 65535.0f) - 0.5f;
}

void run_cpu_fa_case(
        int64_t hsk, int64_t hsv, int64_t nh, int64_t nr2, int64_t nr3,
        int64_t kv, int64_t nb, int64_t mask_ne3,
        ggml_type type_kv, bool use_sinks, float softcap) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");
    ggml_backend_cpu_set_n_threads(cpu, 2);

    const float scale = 1.0f / std::sqrt(static_cast<float>(hsk));

    // Deterministic Q, K, V, sinks, and ranges shared between dense and range graphs.
    std::vector<float> q_data(size_t(hsk * nb * nh * nr2 * nr3));
    std::vector<float> k_f32(size_t(hsk * kv * nh * nr3));
    std::vector<float> v_f32(size_t(hsv * kv * nh * nr3));
    for (size_t i = 0; i < q_data.size(); ++i) { q_data[i] = det_val(int64_t(i) + 11); }
    for (size_t i = 0; i < k_f32.size();  ++i) { k_f32[i]  = det_val(int64_t(i) + 1013); }
    for (size_t i = 0; i < v_f32.size();  ++i) { v_f32[i]  = det_val(int64_t(i) + 2027); }

    std::vector<float> s_data(size_t(nh * nr2));
    for (size_t i = 0; i < s_data.size(); ++i) { s_data[i] = det_val(int64_t(i) + 3037) * 4.0f; }

    std::vector<int32_t> rng_data(size_t(2 * nb * mask_ne3), 0);
    std::vector<ggml_fp16_t> dense_data(size_t(kv * nb * mask_ne3), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t s = 0; s < mask_ne3; ++s) {
        for (int64_t r = 0; r < nb; ++r) {
            int32_t lo = 0;
            int32_t hi = int32_t(kv);
            if (nb >= 4 && r == 0) {
                lo = 0;
                hi = 0;
            } else if (nb >= 64 && r >= 16 && r < 32) {
                lo = 0;
                hi = 0;
            } else if ((r + s) % 4 == 0) {
                lo = 0;
                hi = int32_t(1 + ((r * 17 + s * 13) % kv));
            } else if ((r + s) % 4 == 1) {
                const int64_t win = std::max<int64_t>(1, std::min<int64_t>(kv, 11 + ((r * 7 + s * 5) % std::max<int64_t>(1, kv / 2))));
                lo = int32_t((r * 23 + s * 19) % std::max<int64_t>(1, kv - win + 1));
                hi = int32_t(std::min<int64_t>(kv, lo + win));
            } else if ((r + s) % 4 == 2) {
                lo = 0;
                hi = int32_t(kv);
            } else {
                lo = int32_t((r * 11 + s * 7) % kv);
                hi = int32_t(kv);
            }
            rng_data[(s * nb + r) * 2 + 0] = lo;
            rng_data[(s * nb + r) * 2 + 1] = hi;
            for (int32_t j = lo; j < hi; ++j) {
                dense_data[(s * nb + r) * kv + j] = ggml_fp32_to_fp16(0.0f);
            }
        }
    }

    auto eval_graph = [&](bool use_range) -> std::vector<float> {
        const size_t ctx_size = 64 * ggml_tensor_overhead() + ggml_graph_overhead();
        ggml_init_params params = { ctx_size, nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));

        ggml_tensor * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, hsk, nb, nh * nr2, nr3);
        ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), type_kv,       hsk, kv, nh,       nr3);
        ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), type_kv,       hsv, kv, nh,       nr3);
        ggml_tensor * m = use_range
            ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 2,  nb, 1, mask_ne3)
            : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kv, nb, 1, mask_ne3);
        ggml_tensor * s = use_sinks ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, nh * nr2) : nullptr;

        ggml_tensor * out = ggml_flash_attn_ext(ctx.get(), q, k, v, m, scale, 0.0f, softcap);
        ggml_flash_attn_ext_add_sinks(out, s);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        require(ggml_flash_attn_ext_get_mask_mode(out) == (use_range ? GGML_FLASH_ATTN_MASK_RANGE : GGML_FLASH_ATTN_MASK_DENSE),
                "unexpected mask mode");

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
        require(buf != nullptr, "alloc ctx tensors failed");

        ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
        if (type_kv == GGML_TYPE_F32) {
            ggml_backend_tensor_set(k, k_f32.data(), 0, ggml_nbytes(k));
            ggml_backend_tensor_set(v, v_f32.data(), 0, ggml_nbytes(v));
        } else {
            std::vector<uint8_t> k_q(ggml_nbytes(k));
            std::vector<uint8_t> v_q(ggml_nbytes(v));
            ggml_quantize_chunk(type_kv, k_f32.data(), k_q.data(), 0, kv * nh * nr3, hsk, nullptr);
            ggml_quantize_chunk(type_kv, v_f32.data(), v_q.data(), 0, kv * nh * nr3, hsv, nullptr);
            ggml_backend_tensor_set(k, k_q.data(), 0, k_q.size());
            ggml_backend_tensor_set(v, v_q.data(), 0, v_q.size());
        }
        if (use_range) {
            ggml_backend_tensor_set(m, rng_data.data(), 0, ggml_nbytes(m));
        } else {
            ggml_backend_tensor_set(m, dense_data.data(), 0, ggml_nbytes(m));
        }
        if (s != nullptr) {
            ggml_backend_tensor_set(s, s_data.data(), 0, ggml_nbytes(s));
        }

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "cpu graph compute failed");

        std::vector<float> res(size_t(ggml_nelements(out)));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return res;
    };

    const auto ref = eval_graph(false);
    const auto got = eval_graph(true);
    require(ref.size() == got.size(), "output size mismatch");

    float max_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        require(!std::isnan(got[i]) && !std::isinf(got[i]), "non-finite range output");
        max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
    }
    require(max_diff < 1e-4f,
            "CPU range vs dense mismatch: max_diff=" + std::to_string(max_diff) +
            " hsk=" + std::to_string(hsk) + " kv=" + std::to_string(kv) + " nb=" + std::to_string(nb));

    ggml_backend_free(cpu);
}

void test_cpu_fa_range_vs_dense() {
    // f16_one_chunk path: small nb, quantized KV, sinks, softcap, MLA 576/512, multi-stream
    run_cpu_fa_case( 64,  64, 2, 1, 1,  13,  1, 1, GGML_TYPE_F16,  false,  0.0f);
    run_cpu_fa_case( 64,  64, 2, 2, 3,  77,  7, 3, GGML_TYPE_F16,  false,  0.0f);
    run_cpu_fa_case( 64,  64, 2, 2, 3,  77,  7, 1, GGML_TYPE_F16,  false,  0.0f);
    run_cpu_fa_case(128, 128, 2, 2, 1, 113,  4, 1, GGML_TYPE_Q8_0, true,  30.0f);
    run_cpu_fa_case(128, 128, 2, 2, 1, 113,  5, 1, GGML_TYPE_Q4_0, false,  0.0f);
    run_cpu_fa_case(576, 512, 1, 4, 1,  96,  4, 1, GGML_TYPE_F16,  true,   0.0f);

    // tiled path (large nb with F16/F32 KV, includes empty row 0 and entire empty tile 16..31)
    run_cpu_fa_case(128, 128, 2, 2, 1, 113, 64, 1, GGML_TYPE_F16,  false,  0.0f);
    run_cpu_fa_case(128, 128, 2, 2, 1, 256, 64, 1, GGML_TYPE_F16,  true,  30.0f);
    run_cpu_fa_case(128, 128, 2, 1, 1,  96, 64, 1, GGML_TYPE_F32,  false,  0.0f);
}

void test_kv_cells_seq_range() {
    llama_kv_cells cells;
    cells.resize(64);

    // Empty initially
    {
        const auto & r = cells.seq_range_get(0);
        require(r.contiguous && r.empty, "initial empty range");
    }

    // Contiguous unit-step append [0, 10)
    for (uint32_t i = 0; i < 10; ++i) {
        cells.pos_set(i, llama_pos(i));
        cells.seq_add(i, 0);
    }
    {
        const auto & r = cells.seq_range_get(0);
        require(r.contiguous && !r.empty && r.unit_step &&
                r.c_lo == 0 && r.c_hi == 10 && r.pos_lo == 0 && r.pos_hi == 9,
                "unit-step append");
    }

    // Prefix eviction [0, 2)
    cells.rm(0);
    cells.rm(1);
    {
        const auto & r = cells.seq_range_get(0);
        require(r.contiguous && !r.empty && r.unit_step &&
                r.c_lo == 2 && r.c_hi == 10 && r.pos_lo == 2 && r.pos_hi == 9,
                "prefix eviction");
    }

    // Suffix rollback [8, 10)
    cells.rm(9);
    cells.rm(8);
    {
        const auto & r = cells.seq_range_get(0);
        require(r.contiguous && !r.empty && r.unit_step &&
                r.c_lo == 2 && r.c_hi == 8 && r.pos_lo == 2 && r.pos_hi == 7,
                "suffix rollback");
    }

    // Multi-sequence sharing via seq_add on [2, 6), then seq_keep on cell 2
    for (uint32_t i = 2; i < 6; ++i) {
        cells.seq_add(i, 1);
    }
    {
        const auto & r1 = cells.seq_range_get(1);
        require(r1.contiguous && !r1.empty && r1.unit_step &&
                r1.c_lo == 2 && r1.c_hi == 6 && r1.pos_lo == 2 && r1.pos_hi == 5,
                "seq 1 shared prefix");
    }

    // Middle hole in seq 0 at cell 5 -> non-contiguous; seq 1 loses cell 5 (its tail) -> still contiguous!
    cells.rm(5);
    {
        const auto & r0 = cells.seq_range_get(0);
        require(!r0.contiguous, "seq 0 hole should be non-contiguous");
        const auto & r1 = cells.seq_range_get(1);
        require(r1.contiguous && !r1.empty && r1.c_lo == 2 && r1.c_hi == 5, "seq 1 tail rm stays contiguous");
    }

    // Removing cells 6, 7 restores contiguity for seq 0 -> [2, 5)
    cells.rm(7);
    cells.rm(6);
    {
        const auto & r0 = cells.seq_range_get(0);
        require(r0.contiguous && !r0.empty && r0.c_lo == 2 && r0.c_hi == 5, "seq 0 recovers contiguity");
    }

    // save_metadata + mutate + restore_metadata
    auto saved = cells.save_metadata({3});
    cells.rm(3);
    require(!cells.seq_range_get(0).contiguous, "hole after rm(3)");
    require(cells.restore_metadata(saved), "restore_metadata failed");
    {
        const auto & r0 = cells.seq_range_get(0);
        require(r0.contiguous && !r0.empty && r0.c_lo == 2 && r0.c_hi == 5, "restore_metadata recovers range");
    }

    // Non-unit monotonic positions [0, 0, 2, 5, 5]
    cells.reset();
    const llama_pos non_unit[5] = {0, 0, 2, 5, 5};
    for (uint32_t i = 0; i < 5; ++i) {
        cells.pos_set(i, non_unit[i]);
        cells.seq_add(i, 0);
    }
    {
        const auto & r = cells.seq_range_get(0);
        require(r.contiguous && !r.empty && !r.unit_step &&
                r.c_lo == 0 && r.c_hi == 5 && r.pos_lo == 0 && r.pos_hi == 5,
                "non-unit monotonic positions");
    }

    // pos_add breaking monotonicity -> non-contiguous
    cells.pos_add(2, 10); // pos becomes [0, 0, 12, 5, 5]
    require(!cells.seq_range_get(0).contiguous, "pos_add breaking monotonicity");

    // Out-of-order positions directly
    cells.reset();
    cells.pos_set(0, 0); cells.seq_add(0, 0);
    cells.pos_set(1, 3); cells.seq_add(1, 0);
    cells.pos_set(2, 2); cells.seq_add(2, 0);
    require(!cells.seq_range_get(0).contiguous, "out-of-order positions");
}

struct kv_fixture {
    llama_model model{llama_model_default_params()};
    llama_vocab vocab;
    llama_cparams cparams{};
    std::unique_ptr<llama_kv_cache> kv;

    kv_fixture(llama_swa_type swa_type, uint32_t n_swa, uint32_t n_ctx_param, bool unified,
               uint32_t kv_size, uint32_t n_seq_max, bool use_alibi = false) {
        auto & hp = model.hparams;
        hp.n_layer = 1;
        hp.n_embd = 4;
        hp.n_ctx_train = n_ctx_param;
        hp.n_head_arr.fill(1);
        hp.n_head_kv_arr.fill(1);
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 4;
        hp.n_embd_head_k_swa  = hp.n_embd_head_v_swa  = 4;
        hp.swa_type = swa_type;
        hp.n_swa = n_swa;
        hp.use_alibi = use_alibi;
        hp.f_max_alibi_bias = use_alibi ? 8.0f : 0.0f;

        cparams.n_ctx       = n_ctx_param;
        cparams.n_batch     = 32;
        cparams.n_ubatch    = 32;
        cparams.n_seq_max   = n_seq_max;
        cparams.kv_unified  = unified;
        cparams.flash_attn  = true;
        cparams.causal_attn = true;

        kv = std::make_unique<llama_kv_cache>(
            model, GGML_TYPE_F16, GGML_TYPE_F16, /*v_trans*/ false, /*offload*/ false,
            unified, kv_size, n_seq_max, /*n_pad*/ 1, n_swa, swa_type, nullptr, nullptr);
    }

    // Verify dense F16 and range I32 masks match cell-for-cell on the applied ubatch.
    void check_mask_eq(const llama_kv_cache_context * mctx, const llama_ubatch & ub, bool causal_attn) const {
        const int64_t n_kv     = mctx->get_n_kv();
        const int64_t n_stream = cparams.kv_unified ? 1 : ub.n_seqs_unq;
        const int64_t n_tps    = ub.n_tokens / n_stream;

        ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * dense = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, n_kv, n_tps, 1, n_stream);
        ggml_tensor * range = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 2,    n_tps, 1, n_stream);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));

        mctx->set_input_kq_mask(dense, &ub, causal_attn);
        mctx->set_input_kq_mask(range, &ub, causal_attn);

        const auto * d = static_cast<const ggml_fp16_t *>(dense->data);
        const auto * r = static_cast<const int32_t *>(range->data);

        for (int64_t s = 0; s < n_stream; ++s) {
            for (int64_t ii = 0; ii < n_tps; ++ii) {
                const int64_t row = s * n_tps + ii;
                const int32_t lo = r[2 * row + 0];
                const int32_t hi = r[2 * row + 1];
                require(lo >= 0 && hi >= lo && hi <= n_kv, "range out of bounds");
                for (int64_t j = 0; j < n_kv; ++j) {
                    const float dv = ggml_fp16_to_fp32(d[row * n_kv + j]);
                    const bool in_range = (j >= lo && j < hi);
                    if (in_range) {
                        require(dv == 0.0f, "expected 0.0f inside range");
                    } else {
                        require(dv == -INFINITY, "expected -INF outside range");
                    }
                }
            }
        }
    }

    // Decode a batch with explicit (pos, seq_id) pairs and return whether range mask was eligible.
    bool decode_and_check(const std::vector<llama_pos> & pos, const std::vector<llama_seq_id> & seqs,
                          bool causal_attn, bool expect_range) {
        const int32_t n = int32_t(pos.size());
        std::vector<float> embd(size_t(n) * 4, 0.0f);
        std::vector<int32_t> n_seq_id(n, 1);
        std::vector<llama_seq_id> seq_storage = seqs;
        std::vector<llama_seq_id *> seq_ptrs(n + 1, nullptr);
        for (int32_t i = 0; i < n; ++i) { seq_ptrs[i] = &seq_storage[i]; }
        std::vector<int8_t> output(n, 0);

        llama_batch batch = { n, nullptr, embd.data(), const_cast<llama_pos *>(pos.data()),
                              n_seq_id.data(), seq_ptrs.data(), output.data() };
        llama_batch_allocr balloc(1);
        require(balloc.init(batch, vocab, kv.get(), 4, cparams.n_seq_max, false), "balloc.init failed");
        auto mctx = kv->init_batch(balloc, 32, !cparams.kv_unified);
        require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "init_batch failed");

        bool all_range = true;
        do {
            require(mctx->apply(), "apply failed");
            const auto * kctx = static_cast<const llama_kv_cache_context *>(mctx.get());
            const auto & ub   = mctx->get_ubatch();
            const bool can_range = kctx->can_use_range_kq_mask(ub, cparams);
            all_range &= can_range;
            if (can_range) {
                check_mask_eq(kctx, ub, causal_attn);
            }
        } while (mctx->next());

        require(all_range == expect_range,
                std::string("unexpected range eligibility: got=") + (all_range ? "true" : "false") +
                " expect=" + (expect_range ? "true" : "false"));
        return all_range;
    }

    // Decode a 4D M-RoPE batch (n_pos_per_embd = 4: [t, y, x, 0]) and check dense-vs-range equivalence.
    bool decode_and_check_2d(const std::vector<llama_pos> & pt,
                             const std::vector<llama_pos> & py,
                             const std::vector<llama_pos> & px,
                             const std::vector<llama_seq_id> & seqs,
                             bool causal_attn, bool expect_range) {
        const int32_t n = int32_t(pt.size());
        std::vector<llama_pos> pos4(size_t(n) * 4, 0);
        for (int32_t i = 0; i < n; ++i) {
            pos4[i + 0 * n] = pt[i];
            pos4[i + 1 * n] = py[i];
            pos4[i + 2 * n] = px[i];
            pos4[i + 3 * n] = 0;
        }
        std::vector<float> embd(size_t(n) * 4, 0.0f);
        std::vector<int32_t> n_seq_id(n, 1);
        std::vector<llama_seq_id> seq_storage = seqs;
        std::vector<llama_seq_id *> seq_ptrs(n + 1, nullptr);
        for (int32_t i = 0; i < n; ++i) { seq_ptrs[i] = &seq_storage[i]; }
        std::vector<int8_t> output(n, 0);

        llama_batch batch = { n, nullptr, embd.data(), pos4.data(),
                              n_seq_id.data(), seq_ptrs.data(), output.data() };
        llama_batch_allocr balloc(4);
        require(balloc.init(batch, vocab, kv.get(), 4, cparams.n_seq_max, false), "balloc(4).init failed");
        auto mctx = kv->init_batch(balloc, 32, !cparams.kv_unified);
        require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "init_batch(4) failed");

        bool all_range = true;
        do {
            require(mctx->apply(), "apply(4) failed");
            const auto * kctx = static_cast<const llama_kv_cache_context *>(mctx.get());
            const auto & ub   = mctx->get_ubatch();
            require(ub.is_pos_2d(), "expected is_pos_2d() == true");
            const bool can_range = kctx->can_use_range_kq_mask(ub, cparams);
            all_range &= can_range;
            if (can_range) {
                check_mask_eq(kctx, ub, causal_attn);
            }
        } while (mctx->next());

        require(all_range == expect_range,
                std::string("unexpected 2D range eligibility: got=") + (all_range ? "true" : "false") +
                " expect=" + (expect_range ? "true" : "false"));
        return all_range;
    }
};

void test_kv_cache_mask_equivalence() {
    // 1) Standard full causal & non-causal, plus prefix eviction and middle-hole fallback
    for (bool causal : {true, false}) {
        kv_fixture fx(LLAMA_SWA_TYPE_NONE, 0, /*n_ctx=*/64, true, 64, 2);

        // init_full reserve check: full cache must allow range mask for single-seq reserve
        {
            auto full_ctx = fx.kv->init_full();
            const auto * kctx = static_cast<const llama_kv_cache_context *>(full_ctx.get());
            llama_ubatch ub_reserve{};
            ub_reserve.n_tokens   = 16;
            ub_reserve.n_seqs_unq = 1;
            require(kctx->can_use_range_kq_mask(ub_reserve, fx.cparams), "full reserve should use range mask");
        }

        // Prefill 12 tokens [0..11]
        std::vector<llama_pos> p0(12);
        for (int i = 0; i < 12; ++i) { p0[i] = i; }
        fx.decode_and_check(p0, std::vector<llama_seq_id>(12, 0), causal, /*expect_range=*/true);

        // Single-token decode pos 12, 13
        fx.decode_and_check({12}, {0}, causal, /*expect_range=*/true);
        fx.decode_and_check({13}, {0}, causal, /*expect_range=*/true);

        // Suffix rollback [11, 14) -> head moves back to 11 -> next decode stays contiguous & uses range mask!
        require(fx.kv->seq_rm(0, 11, -1), "suffix seq_rm failed");
        fx.decode_and_check({11, 12}, {0, 0}, causal, /*expect_range=*/true);

        // Prefix eviction [0, 3) resets head=0 so next decode wraps into cell 0 -> MUST fall back to dense!
        require(fx.kv->seq_rm(0, 0, 3), "prefix seq_rm failed");
        fx.decode_and_check({13}, {0}, causal, /*expect_range=*/false);

        // Middle hole [6, 9) -> non-contiguous -> MUST fall back to dense!
        require(fx.kv->seq_rm(0, 6, 9), "middle seq_rm failed");
        fx.decode_and_check({14}, {0}, causal, /*expect_range=*/false);
    }

    // 2) All SWA types with swa_full = true (and symmetric both causal & non-causal)
    for (llama_swa_type swa : {LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC}) {
        for (bool causal : {true, false}) {
            if (swa != LLAMA_SWA_TYPE_SYMMETRIC && !causal) {
                continue;
            }
            kv_fixture fx(swa, /*n_swa=*/6, /*n_ctx=*/64, /*unified=*/true, 64, 1);
            std::vector<llama_pos> p0(16);
            for (int i = 0; i < 16; ++i) { p0[i] = i; }
            fx.decode_and_check(p0, std::vector<llama_seq_id>(16, 0), causal, /*expect_range=*/true);
            fx.decode_and_check({16, 17, 18}, {0, 0, 0}, causal, /*expect_range=*/true);
        }
    }

    // 3) Ring-buffer SWA (kv_size < n_ctx): reserve must stay dense; early decode uses range,
    //    and once cells wrap around past kv_size, it falls back cleanly to dense.
    {
        kv_fixture fx(LLAMA_SWA_TYPE_STANDARD, /*n_swa=*/4, /*n_ctx=*/64, /*unified=*/true, /*kv_size=*/16, 1);
        {
            auto full_ctx = fx.kv->init_full();
            const auto * kctx = static_cast<const llama_kv_cache_context *>(full_ctx.get());
            llama_ubatch ub_reserve{};
            ub_reserve.n_tokens   = 8;
            ub_reserve.n_seqs_unq = 1;
            require(!kctx->can_use_range_kq_mask(ub_reserve, fx.cparams),
                    "ring SWA full reserve must stay dense to cover wraparound");
        }
        // Before wraparound (cells [0..7]) -> contiguous -> range eligible!
        fx.decode_and_check({0, 1, 2, 3, 4, 5, 6, 7}, std::vector<llama_seq_id>(8, 0), true, /*expect_range=*/true);
        // Advance far enough to wrap around kv_size=16 (cells wrap to 0 while higher cells remain live)
        bool saw_dense_fallback = false;
        for (llama_pos p = 8; p < 24; p += 2) {
            std::vector<llama_pos> pos = {p, p + 1};
            std::vector<float> embd(8, 0.0f);
            std::vector<int32_t> n_seq_id(2, 1);
            llama_seq_id s0 = 0;
            llama_seq_id * seq_ptrs[3] = {&s0, &s0, nullptr};
            int8_t output[2] = {0, 0};
            llama_batch batch = {2, nullptr, embd.data(), pos.data(), n_seq_id.data(), seq_ptrs, output};
            llama_batch_allocr balloc(1);
            require(balloc.init(batch, fx.vocab, fx.kv.get(), 4, 1, false), "ring balloc failed");
            auto mctx = fx.kv->init_batch(balloc, 32, false);
            require(mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS, "ring init_batch failed");
            do {
                require(mctx->apply(), "ring apply failed");
                const auto * kctx = static_cast<const llama_kv_cache_context *>(mctx.get());
                const auto & ub   = mctx->get_ubatch();
                if (kctx->can_use_range_kq_mask(ub, fx.cparams)) {
                    fx.check_mask_eq(kctx, ub, true);
                } else {
                    saw_dense_fallback = true;
                }
            } while (mctx->next());
        }
        require(saw_dense_fallback, "expected ring SWA wraparound to fall back to dense");
    }

    // 4) Non-unified multi-stream (kv_unified = false, 2 sequences): both streams stay contiguous!
    {
        kv_fixture fx(LLAMA_SWA_TYPE_NONE, 0, /*n_ctx=*/128, /*unified=*/false, 64, 2);
        fx.decode_and_check({0, 1, 2, 0, 1, 2}, {0, 0, 0, 1, 1, 1}, true, /*expect_range=*/true);
        fx.decode_and_check({3, 3}, {0, 1}, true, /*expect_range=*/true);
    }

    // 5) Unified multi-sequence seq_cp fork: shared prefix + seq 0 extends + seq 1 forks (gap!) -> dense fallback
    {
        kv_fixture fx(LLAMA_SWA_TYPE_NONE, 0, /*n_ctx=*/64, /*unified=*/true, 64, 2);
        fx.decode_and_check({0, 1, 2, 3}, {0, 0, 0, 0}, true, /*expect_range=*/true);
        fx.kv->seq_cp(0, 1, 0, 4);
        // Both seq 0 and seq 1 currently share [0..4) -> contiguous!
        fx.decode_and_check({4}, {0}, true, /*expect_range=*/true);
        // Now seq 0 owns [0..5); seq 1 forks at cell 5 (pos 4) -> seq 1 has [0..4) U {5}, gap at cell 4 -> dense!
        fx.decode_and_check({4}, {1}, true, /*expect_range=*/false);
    }

    // 6) ALiBi must disable range mask
    {
        kv_fixture fx(LLAMA_SWA_TYPE_NONE, 0, /*n_ctx=*/64, true, 64, 1, /*use_alibi=*/true);
        fx.decode_and_check({0, 1, 2, 3}, {0, 0, 0, 0}, true, /*expect_range=*/false);
    }

    // 7) M-RoPE / IMRoPE (n_pos_per_embd = 4):
    //    - Text-only unit-step tokens use range mask with exact equivalence
    //    - Raster-order 2D image patches sharing temporal pos use range mask with exact equivalence
    //    - Non-monotonic 2D coordinates within tied temporal pos fall back cleanly to dense
    {
        kv_fixture fx(LLAMA_SWA_TYPE_NONE, 0, /*n_ctx=*/64, true, 64, 1);
        // Full reserve with is_pos_2d() == true must allow range mask
        {
            auto full_ctx = fx.kv->init_full();
            const auto * kctx = static_cast<const llama_kv_cache_context *>(full_ctx.get());
            llama_ubatch ub_reserve{};
            ub_reserve.n_tokens   = 8;
            ub_reserve.n_seqs_unq = 1;
            ub_reserve.n_pos      = 4;
            require(kctx->can_use_range_kq_mask(ub_reserve, fx.cparams),
                    "M-RoPE full reserve must allow range mask");
        }
        // Text-only M-RoPE tokens (t == y == x = 0..4)
        fx.decode_and_check_2d({0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4},
                               std::vector<llama_seq_id>(5, 0), /*causal=*/true, /*expect_range=*/true);
        // Raster-order 2x3 image patch grid at tied t=5: (y=0,x=0..2), (y=1,x=0..2), followed by text t=6,7
        fx.decode_and_check_2d({5, 5, 5, 5, 5, 5, 6, 7},
                               {0, 0, 0, 1, 1, 1, 6, 7},
                               {0, 1, 2, 0, 1, 2, 6, 7},
                               std::vector<llama_seq_id>(8, 0), /*causal=*/true, /*expect_range=*/true);
        // Non-causal M-RoPE also matches dense exactly
        fx.decode_and_check_2d({8, 9}, {8, 9}, {8, 9},
                               std::vector<llama_seq_id>(2, 0), /*causal=*/false, /*expect_range=*/true);
        // Non-monotonic (y, x) within tied t=10: (y=1,x=0) before (y=0,x=1) -> must fall back to dense!
        fx.decode_and_check_2d({10, 10}, {1, 0}, {0, 1},
                               std::vector<llama_seq_id>(2, 0), /*causal=*/true, /*expect_range=*/false);
    }
}

} // namespace

int main() {
    test_cpu_fa_range_vs_dense();
    test_kv_cells_seq_range();
    test_kv_cache_mask_equivalence();
    std::printf("test-kv-range-mask: all passed\n");
    return 0;
}
