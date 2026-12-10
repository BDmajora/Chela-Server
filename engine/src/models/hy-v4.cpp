// SPDX-License-Identifier: MIT
#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"

#include <algorithm>
#include <cmath>

// Ported from ggml-org/llama.cpp src/models/hy-v4.cpp (snapshot d50776f4637784862e6dc3cffbd3b89f8cf9232c).

// iHC (independent Hyper-Connections) helpers. Same layout as the DeepSeek-V4 HC, but without
// the comb/sinkhorn term: hc_fn makes only 2*hc coefficients (pre + post). The streams mix
// through the pre-reduce / post-distribute round trip instead.

static size_t hy_v4_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * hy_v4_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, hy_v4_elem_offset(t, i0));
}

static ggml_tensor * hy_v4_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], hy_v4_elem_offset(t, i0));
}

// reduce hc streams x[:,i,:] weighted by w[i,:] -> [n_embd, n_tokens]
// reference runs this in fp32 (inside the float() / autocast(fp32) context)
static ggml_tensor * hy_v4_hc_reduce(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * w, int64_t hc, int64_t n_embd, int64_t nt, ggml_type out_type) {
    ggml_tensor * x_f32 = ggml_cast(ctx0, x, GGML_TYPE_F32);
    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x_f32, n_embd, nt, x_f32->nb[2], ih * x_f32->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, w, 1, nt, w->nb[1], ih * w->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }
    return ggml_cast(ctx0, result, out_type);
}

llm_build_hy_v4::hc_pre
llm_build_hy_v4::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm); // [2*hc, nt]
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = hy_v4_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = hy_v4_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = hy_v4_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = hy_v4_view_1d(ctx0, hc_base, hc, hc);

    // pre = sigmoid(mixes[:hc]*scale_pre + base_pre) + eps
    ggml_tensor * pre = hy_v4_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_mul(ctx0, pre, scale_pre);
    pre = ggml_add(ctx0, pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    // post = magnitude*sigmoid(mixes[hc:2hc]*scale_post + base_post) + eps
    ggml_tensor * post = hy_v4_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_mul(ctx0, post, scale_post);
    post = ggml_add(ctx0, post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale(ctx0, post, hparams.hc_magnitude);
    post = ggml_scale_bias(ctx0, post, 1.0f, hparams.dsv4_hc_eps);
    cb(post, "hc_post_gate", il);

    return { hy_v4_hc_reduce(ctx0, x, pre, hc, n_embd, nt, x->type), post };
}

ggml_tensor * llm_build_hy_v4::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        int il) const {
    GGML_UNUSED(il);
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hc);

    // reference HC post runs entirely in fp32 to avoid bf16 rounding accumulation
    // across 78 layers: post.float() * x.float() + residual.float() -> .to(dtype)
    ggml_tensor * x_f32    = ggml_cast(ctx0, x, GGML_TYPE_F32);
    ggml_tensor * post_f32 = ggml_cast(ctx0, post, GGML_TYPE_F32);
    ggml_tensor * res_f32  = ggml_cast(ctx0, residual, GGML_TYPE_F32);

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * res_i  = ggml_view_2d(ctx0, res_f32, n_embd, nt, res_f32->nb[2], i * res_f32->nb[1]);
        ggml_tensor * post_i = ggml_view_2d(ctx0, post_f32, 1, nt, post_f32->nb[1], i * post_f32->nb[0]);
        ggml_tensor * cur = ggml_add(ctx0, res_i, ggml_mul(ctx0, x_f32, post_i));
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    // cast back to the original type (bf16)
    out = ggml_cast(ctx0, out, residual->type);
    return out; // [n_embd, hc, nt]
}

ggml_tensor * llm_build_hy_v4::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = build_lora_mm(hc_fn, flat_norm); // [hc, nt]
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_mul(ctx0, mixes, hc_scale);
    pre = ggml_add(ctx0, pre, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return hy_v4_hc_reduce(ctx0, x, pre, hc, n_embd, nt, x->type);
}

ggml_tensor * llm_build_hy_v4::build_attention(
        llm_graph_input_attn_k * inp_attn,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        float kq_scale,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    ggml_tensor * q = build_lora_mm(layer.wq_a, cur);
    q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    q = build_lora_mm(layer.wq_b, q);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);
    q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, rope_factors, n_embd_head_qk_rope, rope_type,
            n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q_pe, "q_pe", il);
    k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, rope_factors, n_embd_head_qk_rope, rope_type,
            n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    // MLA absorption: q_nope @ wk_b -> compressed space
    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    // MLA-as-MQA; wo applied manually below so the gated-MLA gate can sit before o_proj
    ggml_tensor * attn = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b, kq_scale, il);
    cb(attn, "attn_kqv", il); // [n_head * n_embd_head_v, n_tokens]

    // gated MLA: elementwise sigmoid gate on the decompressed attention output
    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    gate = ggml_sigmoid(ctx0, gate);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llm_build_hy_v4::build_indexer_top_k(
        llm_graph_input_attn_k_dsa * inp_attn_dsa,
        ggml_tensor * cur,
        ggml_tensor * qr,
        ggml_tensor * inp_pos,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_indexer_head = hparams.indexer_n_head;
    const int64_t n_embd_indexer = hparams.indexer_head_size;
    const int64_t n_rot_idx      = hparams.n_rot();
    const int64_t n_offs_idx     = n_embd_indexer - n_rot_idx;
    GGML_ASSERT(n_rot_idx > 0 && n_offs_idx > 0);

    // nope rows come first, so rope only the last n_rot_idx rows, same as the MLA path
    ggml_tensor * iq = build_lora_mm(layer.indexer_attn_q_b, qr);

    iq = ggml_reshape_3d(ctx0, iq, n_embd_indexer, n_indexer_head, n_tokens);

    iq = ggml_rope_ext(ctx0, iq, inp_pos, nullptr, n_rot_idx, rope_type, n_ctx_orig,
            cparams.rope_freq_base, cparams.rope_freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    iq = ggml_rope_set_offset(iq, n_offs_idx);
    cb(iq, "indexer_q", il);

    ggml_tensor * ik = build_lora_mm(layer.indexer_attn_k, cur);

    ik = build_norm(ik, layer.indexer_k_norm, layer.indexer_k_norm_b, LLM_NORM, il);

    ik = ggml_reshape_3d(ctx0, ik, n_embd_indexer, 1, n_tokens);

    ik = ggml_rope_ext(ctx0, ik, inp_pos, nullptr, n_rot_idx, rope_type, n_ctx_orig,
            cparams.rope_freq_base, cparams.rope_freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    ik = ggml_rope_set_offset(ik, n_offs_idx);
    cb(ik, "indexer_k", il);

    // the reference applies a Hadamard rotation here, but it only helps its FP8 kernels.
    // it is orthogonal, so it does not change q.k and we can skip it.

    const auto * mctx_lid   = inp_attn_dsa->mctx->get_lid();
    const auto & k_idxs_lid = inp_attn_dsa->get_k_idxs_lid();
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, ik, k_idxs_lid, il));

    ggml_tensor * iw = build_lora_mm(layer.indexer_proj, cur);

    ik = mctx_lid->get_k(ctx0, il);

    const auto n_stream = ik->ne[3];
    iq = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], iq->ne[2]/n_stream, n_stream,
            iq->nb[1], iq->nb[2], iq->nb[3]/n_stream, 0);
    iw = ggml_view_4d(ctx0, iw, iw->ne[0], iw->ne[1]/n_stream, iw->ne[2], n_stream,
            iw->nb[1], iw->nb[2]/n_stream, iw->nb[3]/n_stream, 0);

    // fold both reference scale factors into the weights before the big score tensor
    iw = ggml_scale(ctx0, iw, 1.0f / sqrtf(float(n_embd_indexer * n_indexer_head)));

    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, ik, iw, inp_attn_dsa->self_kq_mask_lid);
    cb(score, "indexer_score", il);

    const int64_t n_top_k = std::min<int64_t>(score->ne[0], hparams.indexer_top_k);

    return ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
}

llm_build_hy_v4::attn_dsa
llm_build_hy_v4::build_attention_dsa(
        llm_graph_input_attn_k_dsa * inp_attn_dsa,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * last_top_k,
        float kq_scale,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);

    ggml_tensor * top_k = last_top_k;
    if (hparams.is_indexer_full(il)) {
        top_k = build_indexer_top_k(inp_attn_dsa, cur, qr, inp_pos, il);
        cb(top_k, "top_k", il);
    }
    GGML_ASSERT(top_k != nullptr);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr);

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);
    q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, rope_factors, n_embd_head_qk_rope, rope_type,
            n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q_pe, "q_pe", il);
    k_pe = ggml_rope_ext(ctx0, k_pe, inp_pos, rope_factors, n_embd_head_qk_rope, rope_type,
            n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    cb(k_pe, "k_pe", il);

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    ggml_tensor * attn = build_attn(inp_attn_dsa,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b,
            top_k, model.dev_layer(il), kq_scale, il);
    cb(attn, "attn_kqv", il);

    ggml_tensor * gate = build_lora_mm(layer.wqkv_gate, cur);
    gate = ggml_sigmoid(ctx0, gate);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn);
    cb(out, "attn_out", il);

    return { out, top_k };
}

llm_build_hy_v4::llm_build_hy_v4(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params),
    model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t n_embd_head_k = hparams.n_embd_head_k_mla();
    const float kq_scale = 1.0f / sqrtf(float(n_embd_head_k));

    ggml_tensor * cur;

    const bool is_dsa = hparams.indexer_top_k > 0;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_input_attn_k     * inp_attn     = is_dsa ? nullptr : build_attn_inp_k();
    llm_graph_input_attn_k_dsa * inp_attn_dsa = is_dsa ? build_attn_inp_k_dsa() : nullptr;
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // top-k of the last "full" indexer layer, reused by the following "shared" layers
    ggml_tensor * last_top_k = nullptr;

    // expand the single embedding into hc parallel residual streams
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL, model.layers[il].hc_attn_fn, model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base, il);
        cur = attn_hc.cur;
        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (is_dsa) {
            attn_dsa attn = build_attention_dsa(inp_attn_dsa, cur, inp_pos, last_top_k, kq_scale, il);
            cur = attn.cur;
            last_top_k = attn.top_k;
        } else {
            cur = build_attention(inp_attn, cur, inp_pos, kq_scale, il);
        }

        inpL = build_hc_post(cur, residual, attn_hc.post, il);
        cb(inpL, "hc_attn_out", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL, model.layers[il].hc_ffn_fn, model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base, il);
        cur = ffn_hc.cur;
        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr, nullptr,
                    layer.ffn_gate, nullptr, nullptr,
                    layer.ffn_down, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    layer.ffn_gate_exps,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr,
                    nullptr);
            cb(moe_out, "ffn_moe_out", il);

            ggml_tensor * ffn_shexp = build_ffn(cur,
                    layer.ffn_up_shexp,   nullptr, nullptr,
                    layer.ffn_gate_shexp, nullptr, nullptr,
                    layer.ffn_down_shexp, nullptr, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);

            cur = ggml_add(ctx0, moe_out, ffn_shexp);
            cb(cur, "ffn_out", il);
        }

        inpL = build_hc_post(cur, residual, ffn_hc.post, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
    }

    // prune to the requested output rows once, after all HC streams are done
    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
