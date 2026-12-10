// SPDX-License-Identifier: MIT
// Graph ported from llama.cpp 2e0d86bebc, with packed projections from 9581154a22.
#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "ssd/ple-reader.h"
#include <algorithm>
#include <cinttypes>

static ggml_tensor * build_ple_embd(
        ggml_context *                 ctx0,
        ggml_backend_sched_t           sched,
        ggml_backend_t                 backend_cpu,
        ssd::ple_reader *              ple_reader,
        llm_graph_result *             res,
        const llama_model &            model,
        const llama_kv_cache_context * mctx_attn,
        int64_t                        n_tokens);

// The fused ops run where the layer's device implements them, else the layer builds their plain form. Upstream's
// fused-op probes decide the same for the hyper connection ops and the top-k mask; its lightning indexer stays fused
// and runs on the CPU there.
bool llm_build_qwen4exp::fused_supported(const ggml_tensor * op, int il) const {
    ggml_backend_dev_t dev = il >= 0 ? model.dev_layer(il) : model.dev_output();
    return dev && ggml_backend_dev_supports_op(dev, op);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// Returns the mixed [n_embd, T] stream; `inject` gets the [hc, T] scatter weights.
ggml_tensor * llm_build_qwen4exp::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [hc_dim] gamma
    // the converter folded each gamma to (1 + w)
    // multiply before flattening so RMS_NORM + MUL fuses on GPU backends
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    xn = ggml_mul(ctx0, xn, ggml_reshape_2d(ctx0, w_norm, n_embd, hc));
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo;
    if (w_down_inject) {
        ggml_tensor * both = build_lora_mm(w_down_inject, xn);
        const int64_t rank = hparams.hc_low_rank;
        lo = ggml_view_2d(ctx0, both, rank, nt, both->nb[1], 0);
        if (!ggml_is_contiguous(lo)) {
            lo = ggml_cont(ctx0, lo);
        }
        if (inject) {
            *inject = ggml_view_2d(ctx0, both, hc, nt, both->nb[1], rank * both->nb[0]);
            if (!ggml_is_contiguous(*inject)) {
                *inject = ggml_cont(ctx0, *inject);
            }
        }
    } else {
        lo = build_lora_mm(w_down, xn);
        if (inject) {
            *inject = build_lora_mm(w_inject, xn);
        }
    }
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.ssd_hc_fused) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        if (!fused_supported(mixed, il)) {
            mixed = nullptr;
        }
    }
    if (!mixed) {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (inject) {
        cb(*inject, "hc_inject", il);
    }

    return mixed;
}

ggml_tensor * llm_build_qwen4exp::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.ssd_hc_fused && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        if (!fused_supported(cur, il)) {
            cur = nullptr;
        }
    }
    if (!cur) {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llm_build_qwen4exp::llm_build_qwen4exp(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        ggml_tensor * inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);
        build_mtp_draft(inpL, sections);
        return;
    }

    // with an MTP head the model's every row reaches the head's cache, so no row is dropped before the last layer
    const bool mtp = hparams.n_mtp > 0;
    const bool tap_final = (size_t) n_layer < cparams.embeddings_layer_inp.size() &&
        cparams.embeddings_layer_inp[n_layer];

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    // Hoist the shared host-side PLE embedding gather to graph entry before tok_embd / Layer 0 so
    // CPU table gathers run together in Split 0 without causing a mid-graph GPU drain at the first PLE layer.
    if (model.per_layer_tok_embd) {
        bool has_ple = false;
        for (int il = 0; il < n_layer; ++il) {
            if (hparams.is_ple(il)) {
                has_ple = true;
                break;
            }
        }
        if (has_ple) {
            ggml_tensor * ple_emb = build_ple_embd(ctx0, sched, backend_cpu, ple_reader, res, model, mctx_hyb->get_attn(), n_tokens);
            ggml_build_forward_expand(gf, ple_emb);
            rs_rows[model.per_layer_tok_embd] = ple_emb;
        }
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // the QSA layers share one set of k-pool inputs
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), mctx_hyb, res_hc, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject, model.layers[il].hc_attn_down_inject,
                &inject, il);

        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, sections, il);
        }

        if (il == n_layer - 1 && inp_out_ids && !mtp && !tap_final) {
            // everything below is per token, so drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, inject, il);

        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject, model.layers[il].hc_ffn_down_inject,
                &inject, il);

        // A prompt ubatch can request no logits. Its final attention/cache
        // updates above still run, but the row selection leaves no FFN work.
        // The streamed expert executor requires at least one input row.
        if (cur->ne[1] > 0) {
            cur = build_layer_ffn(cur, il);
            cb(cur, "ffn_out", il);

            res_hc = build_hc_combine(res_hc, cur, inject, il);
        }

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    ggml_tensor * cur = nullptr;
    if (tap_final) {
        cur = build_hc_mix(res_hc,
                model.hc_head_norm, model.hc_head_down, model.hc_head_up,
                nullptr, nullptr, nullptr, -1);
        res->t_layer_inp[n_layer] = cur;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    if (mtp) {
        // every row's hidden state, before the final mixer: the MTP head's cache rows, and its input for a draft
        ggml_tensor * h_all = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
        build_mtp_cache(inp, inpL, h_all, inp_pos, sections);
        if (inp_out_ids) {
            res_hc = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, h_all, inp_out_ids), n_embd, hc, inp_out_ids->ne[0]);
        }
        res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        cb(res->t_h_nextn, "h_nextn", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
    }

    // the final mixer is the output norm: there is no separate one
    if (cur) {
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    } else {
        cur = build_hc_mix(res_hc,
                model.hc_head_norm, model.hc_head_down, model.hc_head_up,
                nullptr, nullptr, nullptr, -1);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_qwen4exp::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, ggml_is_contiguous(z) ? z : ggml_cont(ctx0, z) };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llm_build_qwen4exp::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llm_build_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, pool_visible, tail_idxs, new_pool_idxs, new_pool_rep, new_pool_pos, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const bool prefix_mask = mctx->get_kpool_prefix_mask();

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= (pool_visible != nullptr) == prefix_mask;
        if (res) {
            res &= (prefix_mask ? pool_visible->ne[0] : pool_mask->ne[1]) == params.ubatch.n_tokens;
        }
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens] when multi-sequence pool offsets are nonzero
    ggml_tensor * pool_visible  = nullptr; // I32 [n_tokens]         when visible pools form a prefix [0, n_visible)
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool*n_new]    members of the blocks to re-pool this ubatch, kpool per block
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llm_build_qwen4exp::llm_graph_input_kpool * llm_build_qwen4exp::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    if (mctx_hyb->get_kpool_prefix_mask()) {
        inp->pool_visible = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp->pool_visible, "qwen4_kpool_visible");
        ggml_set_input(inp->pool_visible);
    } else {
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        ggml_set_name(inp->pool_mask, "qwen4_kpool_mask");
        ggml_set_input(inp->pool_mask);
    }
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_visible ? inp->pool_visible : inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    // flat, so the QSA layers gather with the input itself: a view of a host input is a separate upload
    inp->new_pool_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kpool*inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// Queries per QSA indexer tile. The fused path holds the [n_pool, n_tile] f32 score matrix
// (plus top-k scratch); the unfused path holds [n_pool, n_idx_h * n_tile] f32.
int64_t llama_qwen4exp_qsa_tile_tokens(int64_t n_pool, int64_t n_idx_h, int64_t n_tokens, bool fused) {
    const int64_t budget    = fused ? (int64_t(64) << 20) : (int64_t(128) << 20);
    const int64_t per_token = n_pool * (fused ? int64_t(sizeof(float)) : n_idx_h * int64_t(sizeof(float)));
    const int64_t fit       = budget / std::max<int64_t>(per_token, 1);
    if (fit >= n_tokens) {
        return n_tokens;
    }
    return std::min<int64_t>(n_tokens, std::max<int64_t>(64, fit / 64 * 64));
}

static bool qwen4exp_probe_tiled_select(
        ggml_backend_dev_t dev,
        int64_t            idx_dim,
        int64_t            n_idx_h,
        int64_t            n_tokens,
        int64_t            n_pool,
        ggml_type          type_k_idx,
        int64_t            kpool,
        int64_t            n_top_pool,
        int64_t            n_tail,
        int64_t            n_kv,
        int64_t            n_tile,
        bool               use_visible) {
    if (!dev || n_tokens <= 0 || n_pool <= 0 || n_top_pool <= 0 || n_top_pool > n_pool || n_tile <= 0 ||
            n_tokens > INT32_MAX || n_kv < 0 || n_kv > INT32_MAX || n_top_pool > INT32_MAX || n_tile > INT32_MAX) {
        return false;
    }
    alignas(GGML_MEM_ALIGN) char buf[16 * 1024];
    ggml_init_params p = { sizeof(buf), buf, true };
    ggml_context * pctx = ggml_init(p);
    ggml_tensor * pq  = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tokens);
    ggml_tensor * pk  = ggml_new_tensor_3d(pctx, type_k_idx, idx_dim, 1, n_pool);
    ggml_tensor * pw  = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, std::min<int64_t>(n_tile, n_tokens));
    ggml_tensor * pm  = use_visible
            ? ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_tokens)
            : ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_pool, n_tokens);
    ggml_tensor * pb  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor * pe  = n_tail > 0 ? ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tail, n_tokens) : nullptr;
    ggml_tensor * pop = ggml_lightning_indexer_select(
            pctx, pq, pk, pw, pm, pb, pe,
            (int32_t) n_top_pool, (int32_t) n_kv, 0,
            GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE, (int32_t) n_tile);
    const bool ok = ggml_backend_dev_supports_op(dev, pop);
    ggml_free(pctx);
    return ok;
}

uint32_t llama_qwen4exp_qsa_extra_nodes(
        const llama_model   & model,
        const llama_cparams & cparams,
        uint32_t              n_tokens,
        uint64_t              n_kv,
        ggml_type             type_k_idx,
        ggml_type             type_k_attn,
        ggml_type             type_v_attn,
        ggml_backend_t        backend_cpu) {
    const auto & hparams = model.hparams;
    if (n_tokens == 0 || hparams.indexer_kpool == 0 || hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0) {
        return 0;
    }

    const int64_t   idx_dim   = hparams.indexer_head_size;
    const int64_t   n_idx_h   = hparams.indexer_n_head;
    const uint64_t  n_kv_eff  = std::max<uint64_t>(n_kv, n_tokens);
    const uint64_t  n_seq_max = std::max<uint32_t>(1u, cparams.n_seq_max);
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    uint64_t extra = 0;
    for (uint32_t il = 0; il < hparams.n_layer; ++il) {
        if (hparams.is_recurrent(il) || hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }

        const int64_t  kpool        = hparams.dsv4_compress_ratios[il];
        const uint64_t n_pool_max   = (n_kv_eff / uint64_t(kpool)) * n_seq_max;
        const int64_t  n_pool       = int64_t(std::max<uint64_t>(64u, GGML_PAD(n_pool_max + 1u, 64u)));
        const int64_t  n_pool_tile  = std::max<int64_t>(n_pool, int64_t(n_kv_eff / uint64_t(kpool)));
        const int64_t  n_tile_fused = llama_qwen4exp_qsa_tile_tokens(n_pool_tile, n_idx_h, n_tokens, /*fused=*/true);

        ggml_backend_dev_t dev = model.dev_layer(il);
        const int64_t n_top_pool_probe = std::min<int64_t>(n_pool, int64_t(hparams.indexer_top_k / uint32_t(kpool)));
        const int64_t n_tail_probe     = kpool - 1;
        const int64_t n_sel_probe      = kpool * n_top_pool_probe + n_tail_probe;
        if (dev && n_kv_eff <= INT32_MAX) {
            bool fa_sparse_ok = llm_graph_context::can_use_fa_sparse_idx(
                    hparams, cparams, dev, backend_cpu,
                    hparams.n_embd_head_k(), hparams.n_embd_head_v(),
                    int64_t(n_tokens), int64_t(n_kv_eff),
                    hparams.n_head(il), hparams.n_head_kv(il), 1,
                    n_sel_probe, type_k_attn, type_v_attn, false);
            if (fa_sparse_ok && n_seq_max > 1 && !cparams.kv_unified) {
                fa_sparse_ok = (uint64_t(n_tokens) % n_seq_max == 0) &&
                        llm_graph_context::can_use_fa_sparse_idx(
                                hparams, cparams, dev, backend_cpu,
                                hparams.n_embd_head_k(), hparams.n_embd_head_v(),
                                int64_t(uint64_t(n_tokens) / n_seq_max), int64_t(n_kv_eff),
                                hparams.n_head(il), hparams.n_head_kv(il), int64_t(n_seq_max),
                                n_sel_probe, type_k_attn, type_v_attn, false);
            }
            if (fa_sparse_ok &&
                    qwen4exp_probe_tiled_select(dev, idx_dim, n_idx_h, n_tokens, n_pool, type_k_idx,
                            kpool, n_top_pool_probe, n_tail_probe, int64_t(n_kv_eff), n_tile_fused, /*use_visible=*/true) &&
                    (n_seq_max <= 1 ||
                     qwen4exp_probe_tiled_select(dev, idx_dim, n_idx_h, n_tokens, n_pool, type_k_idx,
                            kpool, n_top_pool_probe, n_tail_probe, int64_t(n_kv_eff), n_tile_fused, /*use_visible=*/false))) {
                // build_qsa_sel() emits a single internally tiled GGML_OP_LIGHTNING_INDEXER_SELECT node (O(1)).
                continue;
            }
        }
        bool fused_indexer = false;
        if (dev) {
            alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
            ggml_init_params p = { sizeof(buf), buf, true };
            ggml_context * pctx = ggml_init(p);
            ggml_tensor * pq  = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, idx_dim, n_idx_h, n_tile_fused);
            ggml_tensor * pk  = ggml_new_tensor_3d(pctx, type_k_idx, idx_dim, 1, n_pool);
            ggml_tensor * pw  = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, n_tile_fused);
            ggml_tensor * pm  = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, n_pool, n_tile_fused);
            ggml_tensor * pop = ggml_lightning_indexer(pctx, pq, pk, pw, pm);
            fused_indexer = ggml_backend_dev_supports_op(dev, pop);
            ggml_free(pctx);
        }

        const int64_t n_tile = fused_indexer
                ? n_tile_fused
                : llama_qwen4exp_qsa_tile_tokens(n_pool_tile, n_idx_h, n_tokens, /*fused=*/false);
        if (n_tile >= int64_t(n_tokens)) {
            continue;
        }

        bool compact_sel = false;
        if (dev) {
            const int64_t n_top_pool = std::min<int64_t>(n_pool, int64_t(hparams.indexer_top_k / uint32_t(kpool)));
            const int64_t n_tail     = kpool - 1;
            alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
            ggml_init_params p = { sizeof(buf), buf, true };
            ggml_context * pctx   = ggml_init(p);
            ggml_tensor * p_keep  = ggml_new_tensor_1d(pctx, type_mask, int64_t(n_kv_eff));
            ggml_tensor * p_topk  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_top_pool, n_tile);
            ggml_tensor * p_score = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_pool, n_tile);
            ggml_tensor * p_pidxs = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_pool);
            ggml_tensor * p_tail  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tail, n_tile);
            ggml_tensor * p_op    = ggml_top_k_mask(pctx, p_keep, p_topk, p_score, p_pidxs, p_tail);
            compact_sel = ggml_backend_dev_supports_op(dev, p_op);
            ggml_free(pctx);
        }

        // Exact upper bound on ggml_tensor objects created per tile in build_qsa_sel():
        // slices/row_mask (4) + indexer score + top_k (1) + selection output + concat tree merge (1).
        const uint64_t slice_nodes = 4u;
        const uint64_t score_nodes = fused_indexer ? 3u : uint64_t(8 + 2 * n_idx_h);
        const uint64_t sel_nodes   = compact_sel ? 1u : 34u;
        const uint64_t per_tile    = slice_nodes + score_nodes + 1u + sel_nodes + 1u;
        const uint64_t n_tiles     = (uint64_t(n_tokens) + uint64_t(n_tile) - 1u) / uint64_t(n_tile);
        const uint64_t layer_extra = 2u + n_tiles * per_tile;
        if (layer_extra >= UINT32_MAX - extra) {
            return UINT32_MAX;
        }
        extra += layer_extra;
    }

    return uint32_t(extra);
}

// Streaming binary-tree concatenation along dim 1: keeps O(N log M) total copy work instead of
// O(N * M) linear growth while expanding each merge immediately so dead intermediates are freed.
static void qwen4exp_concat_tree_push(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        std::vector<ggml_tensor *> & tree,
        ggml_tensor  * tile) {
    ggml_tensor * cur = tile;
    for (size_t lvl = 0; ; ++lvl) {
        if (lvl == tree.size()) {
            tree.push_back(cur);
            return;
        }
        if (tree[lvl] == nullptr) {
            tree[lvl] = cur;
            return;
        }
        cur = ggml_concat(ctx0, tree[lvl], cur, 1);
        ggml_build_forward_expand(gf, cur);
        tree[lvl] = nullptr;
    }
}

static ggml_tensor * qwen4exp_concat_tree_finish(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        const std::vector<ggml_tensor *> & tree) {
    ggml_tensor * out = nullptr;
    for (ggml_tensor * node : tree) {
        if (node != nullptr) {
            out = out ? ggml_concat(ctx0, node, out, 1) : node;
            ggml_build_forward_expand(gf, out);
        }
    }
    return out;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llm_build_qwen4exp::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int *                                   sections,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_keys(inp_kpool->new_pool_idxs);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice)
                                : (ggml_is_contiguous(slice) ? slice : ggml_cont(ctx0, slice));
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = ggml_rope_multi(ctx0, pooled_new, inp_kpool->new_pool_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote.
    // Expand pooled right after scatter_pooled so that when the indexer cache is spilled, both
    // merge into one host split instead of emitting gather_pooled between q (GPU) and
    // lightning_indexer/top_k/sel (which trapped them on CPU before spilled_kv_rows).
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);
    ggml_build_forward_expand(gf, pooled);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    const int64_t n_tail = inp_kpool->tail_idxs->ne[0];
    GGML_ASSERT(kpool*n_top_pool + n_tail == inp_kpool->n_sel);

    const int64_t n_kv     = inp_kpool->n_kv;
    const int64_t n_stream = mctx_hyb->get_n_stream();
    const ggml_type type_k = mctx_hyb->get_attn()->get_k(ctx0, il)->type;
    const ggml_type type_v = mctx_hyb->get_attn()->get_v(ctx0, il)->type;
    // Size tiles against the cache's pool capacity so graph reserve covers runtime ubatches in the same phase.
    const int64_t n_pool_tile  = std::max<int64_t>(n_pool, n_kv / kpool);
    const ggml_type type_pool_mask = GGML_TYPE_F16;
    const int64_t   n_tile_fused   = llama_qwen4exp_qsa_tile_tokens(n_pool_tile, n_idx_h, n_tokens, /*fused=*/true);

    // Probe fused lightning_indexer on a scratch stack context with the tile shape.
    bool fused_indexer = false;
    {
        alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
        ggml_init_params p = { sizeof(buf), buf, true };
        ggml_context * pctx = ggml_init(p);
        ggml_tensor * pq  = ggml_new_tensor_3d(pctx, q->type, idx_dim, n_idx_h, n_tile_fused);
        ggml_tensor * pk  = ggml_new_tensor_3d(pctx, pooled->type, idx_dim, 1, n_pool);
        ggml_tensor * pw  = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_idx_h, n_tile_fused);
        ggml_tensor * pm  = ggml_new_tensor_2d(pctx, type_pool_mask, n_pool, n_tile_fused);
        ggml_tensor * pop = ggml_lightning_indexer(pctx, pq, pk, pw, pm);
        fused_indexer = fused_supported(pop, il);
        ggml_free(pctx);
    }

    const int64_t n_tile = fused_indexer
            ? n_tile_fused
            : llama_qwen4exp_qsa_tile_tokens(n_pool_tile, n_idx_h, n_tokens, /*fused=*/false);

    // Probe direct sparse index output and fused dense mask on the tile shape.
    bool use_sparse_idx = false;
    if (can_use_fa_sparse_idx(model.dev_layer(il),
            hparams.n_embd_head_k(), hparams.n_embd_head_v(),
            n_tokens/n_stream, n_kv,
            hparams.n_head(il), hparams.n_head_kv(il), n_stream,
            inp_kpool->n_sel, type_k, type_v, false)) {
        alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
        ggml_init_params p = { sizeof(buf), buf, true };
        ggml_context * pctx = ggml_init(p);
        ggml_tensor * p_topk  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_top_pool, n_tile);
        ggml_tensor * p_score = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_pool, n_tile);
        ggml_tensor * p_pidxs = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * p_tail  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tail, n_tile);
        ggml_tensor * p_op    = ggml_top_k_idx(pctx, p_topk, nullptr, p_score, p_pidxs, p_tail, (int32_t) n_kv, 0);
        use_sparse_idx = fused_supported(p_op, il);
        ggml_free(pctx);
    }

    bool use_fused_mask = false;
    if (!use_sparse_idx) {
        alignas(GGML_MEM_ALIGN) char buf[8 * 1024];
        ggml_init_params p = { sizeof(buf), buf, true };
        ggml_context * pctx = ggml_init(p);
        ggml_tensor * p_keep  = ggml_new_tensor_1d(pctx, type_mask, n_kv);
        ggml_tensor * p_topk  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_top_pool, n_tile);
        ggml_tensor * p_score = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, n_pool, n_tile);
        ggml_tensor * p_pidxs = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * p_tail  = ggml_new_tensor_2d(pctx, GGML_TYPE_I32, n_tail, n_tile);
        ggml_tensor * p_op    = ggml_top_k_mask(pctx, p_keep, p_topk, p_score, p_pidxs, p_tail);
        use_fused_mask = fused_supported(p_op, il);
        ggml_free(pctx);
    }

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    const float kq_scale = 1.0f/sqrtf((float) idx_dim);

    ggml_tensor * mask_or_vis = inp_kpool->pool_visible ? inp_kpool->pool_visible : inp_kpool->pool_mask;
    ggml_tensor * tail_opt    = n_tail > 0 ? inp_kpool->tail_idxs : nullptr;
    if (use_sparse_idx && q->type == GGML_TYPE_F32 && mask_or_vis != nullptr &&
            (mask_or_vis->type == GGML_TYPE_I32 || mask_or_vis->type == GGML_TYPE_F16) &&
            qwen4exp_probe_tiled_select(model.dev_layer(il), idx_dim, n_idx_h, n_tokens, n_pool, pooled->type,
                    kpool, n_top_pool, n_tail, n_kv, n_tile_fused, mask_or_vis->type == GGML_TYPE_I32)) {
        const int64_t n_w = std::min<int64_t>(n_tile_fused, n_tokens);
        ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_w), kq_scale);
        ggml_tensor * sel = ggml_lightning_indexer_select(
                ctx0, q, pooled, weights, mask_or_vis, inp_kpool->pool_idxs, tail_opt,
                (int32_t) n_top_pool, (int32_t) n_kv, 0,
                GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE, (int32_t) n_tile_fused);
        cb(sel, "indexer_sel", il);
        ggml_build_forward_expand(gf, sel);
        return sel;
    }
    ggml_tensor * keep = (!use_sparse_idx && use_fused_mask)
            ? ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, n_kv), 0.0f)
            : nullptr;

    auto build_tile = [&](ggml_tensor * q_in, ggml_tensor * mask_in, ggml_tensor * pool_idxs_in, ggml_tensor * tail_in) -> ggml_tensor * {
        const int64_t n = q_in->ne[2];
        ggml_tensor * score = nullptr;
        if (fused_indexer) {
            ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n), kq_scale);
            score = ggml_lightning_indexer(ctx0, q_in, pooled, weights, mask_in); // [n_pool, n]
        } else {
            // one product for all heads, then the weighted heads are summed as slices, so nothing is transposed
            ggml_tensor * kq = ggml_mul_mat(ctx0,
                    ggml_reshape_2d(ctx0, pooled, idx_dim, n_pool),
                    ggml_reshape_2d(ctx0, q_in, idx_dim, n_idx_h*n)); // [n_pool, n_idx_h*n]
            kq = ggml_scale(ctx0, ggml_relu(ctx0, kq), kq_scale);
            kq = ggml_reshape_3d(ctx0, kq, n_pool, n_idx_h, n);

            for (int64_t h = 0; h < n_idx_h; ++h) {
                ggml_tensor * slice = ggml_view_2d(ctx0, kq, n_pool, n, kq->nb[2], h*kq->nb[1]);
                score = score ? ggml_add(ctx0, score, slice) : ggml_cont(ctx0, slice);
            }
            score = ggml_add(ctx0, score, ggml_cast(ctx0, mask_in, GGML_TYPE_F32));
        }
        cb(score, "indexer_score", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n], unordered
        cb(top_k, "indexer_top_k", il);

        if (use_sparse_idx) {
            return ggml_top_k_idx(
                    ctx0, top_k, nullptr, score, pool_idxs_in, tail_in,
                    (int32_t) n_kv, 0); // [n_sel, n] I32
        }

        if (use_fused_mask) {
            return ggml_top_k_mask(ctx0, keep, top_k, score, pool_idxs_in, tail_in); // [n_kv, n]
        }

        // the top blocks, then the incomplete tail with n_kv for missing cells
        ggml_tensor * sel_idx = ggml_get_rows(ctx0, pool_idxs_in,
                ggml_reshape_1d(ctx0, top_k, n_top_pool*n)); // [kpool, n_top_pool*n]
        sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n);
        sel_idx = ggml_concat(ctx0, sel_idx, tail_in, 0);
        const int64_t n_sel = sel_idx->ne[0];
        GGML_ASSERT(n_sel == inp_kpool->n_sel);

        ggml_build_forward_expand(gf, sel_idx);

        // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
        // seeding from the score keeps the scatter storage on the layer's device
        ggml_tensor * seed = ggml_view_1d(ctx0, score, 1, 0);

        ggml_tensor * mask_all = ggml_fill(ctx0, type_mask == GGML_TYPE_F32 ? seed : ggml_cast(ctx0, seed, type_mask), -INFINITY);
        mask_all = ggml_repeat_4d(ctx0, mask_all, 1, n_kv + n_sel, n, 1);
        mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n);

        // the scattered values stay f32, set_rows converts them to the mask type
        ggml_tensor * zeros = ggml_fill(ctx0, seed, 0.0f);
        zeros = ggml_repeat_4d(ctx0, zeros, 1, n_sel, n, 1);
        zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n);

        // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
        // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
        // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
        // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n), top_k); // [1, n_top_pool, n]
        ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n, 1), kpool*n_top_pool, n);
        // a tail cell is live unless it is the n_kv sentinel
        ggml_tensor * live_tail = ggml_cast(ctx0, tail_in, GGML_TYPE_F32);
        live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
        ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n]

        // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
        ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
        ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
        idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
        sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

        ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n, 1));

        sel = ggml_view_2d(ctx0, sel, n_kv, n, sel->nb[2], 0);
        sel = ggml_cont(ctx0, sel);
        return sel;
    };

    if (n_tile >= n_tokens) {
        ggml_tensor * mask_in = inp_kpool->pool_visible
                ? ggml_row_mask(ctx0, inp_kpool->pool_visible, type_pool_mask, n_pool, 1)
                : inp_kpool->pool_mask;
        ggml_tensor * sel = build_tile(q, mask_in, inp_kpool->pool_idxs, inp_kpool->tail_idxs);
        cb(sel, "indexer_sel", il);
        ggml_build_forward_expand(gf, sel);
        return sel;
    }

    // Bring compact inputs to the layer's device once so each tile generates its own [n_pool, n]
    // row mask on device (when prefix_mask holds) and avoids materializing a full [n_pool, n_tokens] mask.
    ggml_tensor * pool_idxs    = ggml_cont(ctx0, inp_kpool->pool_idxs);
    ggml_tensor * pool_visible = inp_kpool->pool_visible ? ggml_cont(ctx0, inp_kpool->pool_visible) : nullptr;
    std::vector<ggml_tensor *> sel_tree;
    for (int64_t i0 = 0; i0 < n_tokens; i0 += n_tile) {
        const int64_t n = std::min(n_tile, n_tokens - i0);

        ggml_tensor * q_tile    = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, n,
                q->nb[1], q->nb[2], i0*q->nb[2]);
        ggml_tensor * mask_tile = pool_visible
                ? ggml_row_mask(ctx0,
                        ggml_view_1d(ctx0, pool_visible, n, i0*pool_visible->nb[0]),
                        type_pool_mask, n_pool, 1)
                : ggml_view_2d(ctx0, inp_kpool->pool_mask, n_pool, n,
                        inp_kpool->pool_mask->nb[1], i0*inp_kpool->pool_mask->nb[1]);
        ggml_tensor * tail_tile = ggml_view_2d(ctx0, inp_kpool->tail_idxs, n_tail, n,
                inp_kpool->tail_idxs->nb[1], i0*inp_kpool->tail_idxs->nb[1]);

        ggml_tensor * tile = build_tile(q_tile, mask_tile, pool_idxs, tail_tile);
        // finish this tile before the next one starts, so only one tile's score/top-k scratch is live
        ggml_build_forward_expand(gf, tile);
        qwen4exp_concat_tree_push(ctx0, gf, sel_tree, tile);
    }

    ggml_tensor * sel = qwen4exp_concat_tree_finish(ctx0, gf, sel_tree);
    cb(sel, "indexer_sel", il);
    ggml_build_forward_expand(gf, sel);
    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llm_build_qwen4exp::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    const auto * mctx_cur = inp->mctx;

    ggml_tensor * k_rot = mctx_cur->get_k_rot(il);
    ggml_tensor * v_rot = mctx_cur->get_v_rot(il);

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
    }

    if (v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT((sel->type == GGML_TYPE_I32 ? sel->ne[0] == n_sel : sel->ne[0] == k->ne[2]) && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    // a TurboQuant cache holds rotated, padded keys: the query has to match them
    q = llama_graph_turbo_rotate_q(ctx0, q, k);
    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, n_sel, kq_scale, il);
    cur = llama_graph_turbo_unpad_v(ctx0, cur, v, hparams, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    return cur;
}

ggml_tensor * llm_build_qwen4exp::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, sections, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llm_build_qwen4exp::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta;
    ggml_tensor * alpha;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        if (!ggml_is_contiguous(beta)) {
            beta = ggml_cont(ctx0, beta);
        }
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, mctx_cur->get_r_keep(il), qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    // repeat to match shapes when head keys != value keys; unneeded with the fused GDN
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    std::pair<ggml_tensor *, ggml_tensor *> attn_out = { nullptr, nullptr };
    if (inp->keep >= 0) {
        attn_out = build_delta_net_keep(inp, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else if (keeps_planes()) {
        attn_out = build_delta_net_planes(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else if (n_seq_tokens == 1 && cparams.fused_gdn_ar && cparams.offload_kqv && ssm_states_all->type == GGML_TYPE_F32) {
        // Single-token decode: write the updated state directly into ssm_states_all (plane 0) to skip the state cpy.
        const size_t row_size = ssm_states_all->nb[1];
        const auto   head     = inp->mctx->get_head();
        GGML_ASSERT(ssm_states_all->ne[0] == head_v_dim * head_v_dim * num_v_heads);
        ggml_tensor * planes = ggml_view_3d(ctx0, ssm_states_all, ssm_states_all->ne[0], 1, n_seqs,
                row_size, row_size, head * row_size);
        ggml_tensor * gdn = ggml_gated_delta_net_planes(ctx0, q_conv, k_conv, v_conv, gate, beta, state, planes);
        ggml_backend_buffer_t buf = ssm_states_all->buffer;
        ggml_backend_dev_t    dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        if (!dev && buf && ggml_backend_buffer_is_host(buf) &&
            model.dev_layer(il) && ggml_backend_dev_type(model.dev_layer(il)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            dev = model.dev_layer(il);
        }
        if (dev && dev == model.dev_layer(il) && ggml_backend_dev_supports_op(dev, gdn)) {
            cb(gdn, LLAMA_TENSOR_NAME_FGDN_AR, il);
            attn_out = { ggml_reshape_4d(ctx0, gdn, head_v_dim, num_v_heads, 1, n_seqs), nullptr };
        }
    }
    if (!attn_out.first) {
        attn_out = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state, il);
    }
    ggml_tensor * output = attn_out.first;
    // the new state, unless the delta net wrote it into the rollback planes
    if (attn_out.second) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, attn_out.second,
            ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                         inp->mctx->get_head() * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));
    }

    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llm_build_qwen4exp::build_layer_ffn(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    if (il + 1 < n_layer) {
        cpu_sink_prefetch_hint = build_moe_prefetch_hint(cur, nullptr, model.layers[il + 1].ffn_gate_inp, nullptr,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, n_expert, il);
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);
    cpu_sink_prefetch_hint = nullptr;

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_ple : public llm_graph_input_i {
public:
    llm_graph_input_ple(const llama_model & pmodel,
                        const llama_kv_cache_context * mctx,
                        ssd::ple_reader * ple_reader = nullptr,
                        size_t ple_region_idx = SIZE_MAX)
        : pmodel(pmodel), mctx(mctx), ple_reader(ple_reader), ple_region_idx(ple_region_idx) {}
    virtual ~llm_graph_input_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;
    // the ubatch's rows, read ahead before the graph takes its memory
    void prefetch(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        idx_ubatch = nullptr; // a reused input works its rows out again
        return rows->ne[0] == (int64_t) pmodel.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    ssd::ple_reader * ple_reader     = nullptr;
    size_t            ple_region_idx = SIZE_MAX;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;

    // the rows of the ubatch prefetch() worked out, which its set_input() takes
    std::vector<int32_t> idx;
    const llama_ubatch * idx_ubatch = nullptr;

    void compute_rows(const llama_ubatch * ubatch);
    void dispatch_prefetch() const;
};

void llm_graph_input_ple::dispatch_prefetch() const {
    if (ple_reader && ple_region_idx != SIZE_MAX &&
        ple_reader->submit_async(ple_region_idx, idx.data(), idx.size())) {
        return;
    }
    pmodel.prefetch_ple_rows(idx.data(), idx.size());
}

void llm_graph_input_ple::prefetch(const llama_ubatch * ubatch) {
    compute_rows(ubatch);
    idx_ubatch = ubatch;
    dispatch_prefetch();
}

void llm_graph_input_ple::set_input(const llama_ubatch * ubatch) {
    if (idx_ubatch != ubatch) {
        compute_rows(ubatch);
        dispatch_prefetch();
    }
    idx_ubatch = nullptr;
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

void llm_graph_input_ple::compute_rows(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hp.ple_image_token_id != 0
        ? (llama_token) hp.ple_image_token_id
        : (llama_token) hp.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        return ubatch->token ? ubatch->token[k] : img_tok;
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.ple_ngram_size;
    const int64_t n_heads  = hp.ple_n_heads;
    const int64_t n_prev   = n_gram - 1;

    idx.assign(size_t(n_heads * n_tokens), 0);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        llama_hash_ple_ngram_rows(hp, tok_of(i), prev.data() + i * n_prev, size_t(n_prev), idx.data() + i * n_heads);
    }
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llm_build_qwen4exp::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_keep,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    // keep the last state_cols columns for the next ubatch
    const size_t row_size = ggml_row_size(conv_states_all->type, row_total);

    ggml_tensor * tail = ggml_view_3d(ctx0, conv_input,
            state_cols, channels, n_seqs,
            conv_input->nb[1], conv_input->nb[2],
            ggml_row_size(conv_input->type, conv_input->ne[0] - state_cols));

    ggml_tensor * dst = ggml_view_3d(ctx0, conv_states_all,
            state_cols, channels, n_seqs,
            ggml_row_size(conv_states_all->type, state_cols),
            conv_states_all->nb[1],
            kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));
    // a requested state inside the ubatch: the conv history there (llama_state_seq_keep_at)
    build_conv_keep_at(inp, conv_keep, conv_input, state_cols, channels);
    // a draft's verification leaves its earlier tokens' histories as rollback planes
    build_conv_planes(inp, conv_states_all, conv_input, state_cols, channels);

    return conv_input;
}

ggml_tensor * llm_build_qwen4exp::build_mtp_input(
        ggml_tensor * embd,
        ggml_tensor * h,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = embd->ne[1];
    const auto & nextn = model.layers[il].nextn;

    // [enorm(e) ; hnorm(h)] per hc stream: the embedding repeated, the hidden state normed per stream as the mixers do
    ggml_tensor * e = build_norm(embd, nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e, n_embd, 1, nt), n_embd, hc, nt, 1);
    cb(e, "mtp_enorm", il);

    ggml_tensor * hn = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, h, n_embd, hc, nt), hparams.f_norm_rms_eps);
    hn = ggml_mul(ctx0, hn, ggml_reshape_2d(ctx0, nextn.hnorm, n_embd, hc));
    cb(hn, "mtp_hnorm", il);

    ggml_tensor * cur = build_lora_mm(nextn.eh_proj, ggml_concat(ctx0, e, hn, 0)); // [n_embd, hc, nt]
    cb(cur, "mtp_eh_proj", il);

    return cur;
}

// The hidden state before each token is the ubatch's row before it, the first token's the state its sequence's last
// ubatch left (zero for a new sequence). The ubatch's last row is that state for the next one, and a draft's
// verification leaves the rows before it as rollback planes, as the conv histories do.
ggml_tensor * llm_build_qwen4exp::build_mtp_h_prev(
        llm_graph_input_rs * inp,
        ggml_tensor *        h_all,
        int                  il) {
    const int64_t n_h          = hparams.n_embd_h();
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    ggml_tensor * states_all = inp->mctx->get_h_l(il);
    ggml_tensor * prev = build_rs(inp, states_all, n_h, n_seqs);

    // [n_h, 1 + n_seq_tokens, n_seqs]: the state, then the ubatch's rows
    ggml_tensor * rows = ggml_concat(ctx0,
            ggml_reshape_3d(ctx0, prev, n_h, 1, n_seqs),
            ggml_reshape_3d(ctx0, h_all, n_h, n_seq_tokens, n_seqs), 1);
    cb(rows, "mtp_h_rows", il);

    const auto   head     = inp->mctx->get_head();
    const auto   size     = inp->mctx->get_size();
    const size_t row_size = states_all->nb[1];

    // plane j: the state j tokens before the ubatch's last
    const int64_t n_planes = (keeps_planes() && inp->keep < 0) ? n_seq_tokens : 1;
    for (int64_t j = 0; j < n_planes; ++j) {
        ggml_tensor * src = ggml_view_2d(ctx0, rows, n_h, n_seqs, rows->nb[2], (n_seq_tokens - j) * rows->nb[1]);
        ggml_tensor * dst = ggml_view_2d(ctx0, states_all, n_h, n_seqs, row_size, (size_t(j) * size + head) * row_size);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
    }

    if (inp->keep >= 0) {
        const int64_t n_keep = inp->keep;
        GGML_ASSERT(n_seqs == 1 && n_keep > 0 && n_keep <= n_seq_tokens);
        ggml_tensor * kept = inp->mctx->get_h_keep(il);
        GGML_ASSERT(kept != nullptr);
        ggml_tensor * src = ggml_view_2d(ctx0, rows, n_h, 1, rows->nb[2], n_keep * rows->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, kept));
    }

    ggml_tensor * h_prev = ggml_view_3d(ctx0, rows, n_h, n_seq_tokens, n_seqs, rows->nb[1], rows->nb[2], 0);
    return ggml_reshape_2d(ctx0, ggml_is_contiguous(h_prev) ? h_prev : ggml_cont(ctx0, h_prev), n_h, n_seq_tokens * n_seqs);
}

// A draft step attends to the head's cache rows of the tokens before it, so every token the model decodes leaves its
// row, from its embedding and the hidden state before it. Only the attention's cache writes are kept here: nothing
// reads the block's output, so neither its query projection, attention, nor experts run.
void llm_build_qwen4exp::build_mtp_cache(
        llm_graph_input_mem_hybrid * inp,
        ggml_tensor *                embd,
        ggml_tensor *                h_all,
        ggml_tensor *                inp_pos,
        int *                        sections) {
    const int il = n_layer;
    const auto & layer = model.layers[il];

    ggml_tensor * h_prev = build_mtp_h_prev(inp->get_recr(), h_all, il);
    ggml_tensor * cur = build_mtp_input(embd, h_prev, il);
    cur = build_hc_mix(cur, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, nullptr, layer.hc_attn_down_inject, nullptr, il);

    // KV-cache-only path: omit wq / attn_q_norm / RoPE(Q) / gate / MHA since nothing consumes the attention output.
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    auto * inp_attn = inp->get_attn();
    const auto * mctx_cur = inp_attn->mctx;

    ggml_tensor * k_rot = mctx_cur->get_k_rot(il);
    ggml_tensor * v_rot = mctx_cur->get_v_rot(il);

    if (k_rot) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
    }
    if (v_rot) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
    }

    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
}

// An MTP draft step: the head's block over the hidden states it is given (llm_graph_input_mtp_h), attending to the
// head's cache rows of the model's tokens and of the earlier steps. Its output rows give the next token's logits and
// the hidden state the next step reads. The cache is the attention cache alone: the step leaves the model's states.
void llm_build_qwen4exp::build_mtp_draft(ggml_tensor * embd, int * sections) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int il = n_layer;
    const auto & layer = model.layers[il];

    GGML_ASSERT(hparams.n_mtp == 1 && layer.nextn.eh_proj && "the model has no MTP head");

    ggml_tensor * h           = build_inp_mtp_h();
    auto        * inp_attn    = build_attn_inp_kv();
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * res_hc = build_mtp_input(embd, h, il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
            layer.hc_attn_inject, layer.hc_attn_down_inject, &inject, il);
    cur = build_layer_attn(inp_attn, nullptr, nullptr, cur, inp_pos, sections, il);

    if (inp_out_ids) {
        cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, inject, il);

    cur = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, &inject, il);
    if (cur->ne[1] > 0) {
        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, inject, il);
    }

    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    cur = build_hc_mix(res_hc, layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, nullptr, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    if (mtp_argmax) {
        ggml_tensor * argmax = ggml_argmax(ctx0, cur);
        cb(argmax, "result_argmax", -1);
        res->t_argmax = argmax;
        ggml_build_forward_expand(gf, argmax);
    } else {
        res->t_logits = cur;
        ggml_build_forward_expand(gf, cur);
    }
}

static ggml_tensor * build_ple_embd(
        ggml_context *                 ctx0,
        ggml_backend_sched_t           sched,
        ggml_backend_t                 backend_cpu,
        ssd::ple_reader *              ple_reader,
        llm_graph_result *             res,
        const llama_model &            model,
        const llama_kv_cache_context * mctx_attn,
        int64_t                        n_tokens) {
    const auto & hparams  = model.hparams;
    const int64_t n_heads = hparams.ple_n_heads;

    const size_t region_idx = (ple_reader && sched && backend_cpu &&
                               ssd::ple_reader::should_use_direct(n_tokens, n_heads * n_tokens, hparams.ple_head_dim) &&
                               ssd::ple_reader::supports_tensor(model.per_layer_tok_embd))
        ? ple_reader->find_region(model.per_layer_tok_embd)
        : SIZE_MAX;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_ple>(
        model, mctx_attn, region_idx != SIZE_MAX ? ple_reader : nullptr, region_idx);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = nullptr;
    if (region_idx != SIZE_MAX) {
        // Keep args = { table, rows } so llama_host_gather_bytes() and allocator lifetime tracking see both.
        ggml_tensor * args[] = { model.per_layer_tok_embd, rows };
        emb = ggml_custom_4d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads * n_tokens, 1, 1,
                             args, 2, ssd::ple_reader::ggml_op, /*n_tasks=*/1,
                             ple_reader->region_op_context(region_idx));
        ggml_backend_sched_set_tensor_backend(sched, rows, backend_cpu);
        ggml_backend_sched_set_tensor_backend(sched, emb, backend_cpu);
    } else {
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    return ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
}

ggml_tensor * llm_build_qwen4exp::build_ple(
        llm_graph_input_rs * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;

    ggml_tensor * emb = nullptr;
    auto it = rs_rows.find(model.per_layer_tok_embd);
    if (it != rs_rows.end()) {
        emb = it->second;
    } else {
        emb = build_ple_embd(ctx0, sched, backend_cpu, ple_reader, res, model, mctx_hyb->get_attn(), n_tokens);
        rs_rows[model.per_layer_tok_embd] = emb;
    }
    cb(emb, "ple_embd", il);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a weight over the whole hc*n_embd layout
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        t = ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps);
        t = ggml_mul(ctx0, t, ggml_reshape_2d(ctx0, w, n_embd, hc));
        return t;
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il), inp->mctx->get_p_keep(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
