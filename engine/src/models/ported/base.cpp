#include "base.h"

#include "../../llama-hparams.h"

#include "gguf.h"

llama_model_base::llama_model_base(llama_model & model) :
    model(model),
    type(model.type), arch(model.arch), hparams(model.hparams), vocab(model.vocab), layers(model.layers),
    tok_embd(model.tok_embd), tok_norm(model.tok_norm), tok_norm_b(model.tok_norm_b),
    output(model.output), output_b(model.output_b), output_norm(model.output_norm), output_norm_b(model.output_norm_b),
    per_layer_tok_embd(model.per_layer_tok_embd), per_layer_model_proj(model.per_layer_model_proj),
    per_layer_proj_norm(model.per_layer_proj_norm),
    dense_2_out_layers(model.dense_2_out_layers), dense_2_out_layers_b(model.dense_2_out_layers_b),
    dense_3_out_layers(model.dense_3_out_layers),
    hrm_z_l_init(model.hrm_z_l_init), value_embd(model.value_embd),
    res_scale_in(model.res_scale_in), res_scale_in_b(model.res_scale_in_b),
    tn(model.arch) {
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd, int64_t n_ff, int64_t n_expert, int flags) {
    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd, n_ff * 2, n_expert}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd, n_ff, n_expert}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd, n_ff, n_expert}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid, int64_t n_embd, int64_t n_embd_q, int64_t n_embd_k, int64_t n_embd_v, int flags) {
    const int64_t n_embd_qkv = n_embd_q + n_embd_k + n_embd_v;
    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        return;
    }
    layer.wq   = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd, n_embd_q}, flags);
    layer.wk   = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd, n_embd_k}, flags);
    layer.wv   = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd, n_embd_v}, flags);
    layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias",   bid), {n_embd_q}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias",   bid), {n_embd_k}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias",   bid), {n_embd_v}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    const int64_t id = gguf_find_key(ml.metadata, ml.llm_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str());
    if (id >= 0 && gguf_get_kv_type(ml.metadata, id) == GGUF_TYPE_ARRAY) {
        ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_block());
        return;
    }
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

llama_rope_params llama_model_base::get_rope_params(const llama_cparams & cparams, int il) const {
    llama_rope_params res;
    res.n_rot       = hparams.has_rope(il) ? hparams.n_rot(il) : 0;
    res.type        = hparams.rope_type;
    res.n_ctx_orig  = cparams.n_ctx_orig_yarn;
    res.freq_base   = model.get_rope_freq_base (cparams, il);
    res.freq_scale  = model.get_rope_freq_scale(cparams, il);
    res.ext_factor  = cparams.yarn_ext_factor;
    res.attn_factor = cparams.yarn_attn_factor;
    res.beta_fast   = cparams.yarn_beta_fast;
    res.beta_slow   = cparams.yarn_beta_slow;
    res.factors     = model.get_rope_factors(cparams, il);
    return res;
}

llm_graph_context_ported::llm_graph_context_ported(const llm_graph_params & params) :
    llm_graph_context(params), model(*params.model), ported(*params.model->ported) {
}

ggml_tensor * llm_graph_context_ported::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    ggml_tensor * cur = base::build_inp_embd(tok_embd);
    if (tok_scale != 1.0f && ubatch.token) {
        cur = ggml_scale(ctx0, cur, tok_scale);
        cb(cur, "inp_scaled", -1);
    }
    return cur;
}

ggml_tensor * llm_graph_context_ported::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = ported.get_rope_params(cparams, il);
    if (rp.n_rot <= 0) {
        return cur;
    }
    if (hparams.n_pos_per_embd() > 1) {
        int sections[4];
        std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);
        return ggml_rope_multi(ctx0, cur, pos, rp.factors, rp.n_rot, sections, rp.type, rp.n_ctx_orig,
            rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }
    return ggml_rope_ext(ctx0, cur, pos, rp.factors, rp.n_rot, rp.type, rp.n_ctx_orig,
        rp.freq_base, rp.freq_scale, rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

llm_graph_qkv llm_graph_context_ported::build_qkv(const llama_layer & layer, ggml_tensor * cur, int64_t n_embd_head_q, int64_t n_head_q,
        int64_t n_embd_head_k, int64_t n_head_k, int64_t n_embd_head_v, int64_t n_head_v, int il, bool reshape) const {
    const int64_t n_embd_q = n_embd_head_q*n_head_q;
    const int64_t n_embd_k = n_embd_head_k*n_head_k;
    const int64_t n_embd_v = n_embd_head_v*n_head_v;

    ggml_tensor * q;
    ggml_tensor * k;
    ggml_tensor * v;
    if (layer.wqkv) {
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
        }
        cb(qkv, "wqkv", il);
        const size_t es = ggml_element_size(qkv);
        const auto part = [&](int64_t n, int64_t at) {
            return ggml_cont(ctx0, ggml_view_2d(ctx0, qkv, n, qkv->ne[1], qkv->nb[1], at*es));
        };
        q = part(n_embd_q, 0);
        k = part(n_embd_k, n_embd_q);
        v = part(n_embd_v, n_embd_q + n_embd_k);
    } else {
        const auto project = [&](ggml_tensor * w, ggml_tensor * b) {
            ggml_tensor * x = build_lora_mm(w, cur);
            return b ? ggml_add(ctx0, x, b) : x;
        };
        q = project(layer.wq, layer.wq_b);
        k = project(layer.wk, layer.wk_b);
        v = project(layer.wv, layer.wv_b);
    }
    if (reshape && hparams.f_clamp_kqv > 0.0f) { // else the caller clamps
        for (ggml_tensor ** x : { &q, &k, &v }) {
            *x = ggml_clamp(ctx0, *x, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
        }
    }
    if (reshape) {
        q = ggml_reshape_3d(ctx0, q, n_embd_head_q, n_head_q, q->ne[1]);
        k = ggml_reshape_3d(ctx0, k, n_embd_head_k, n_head_k, k->ne[1]);
        v = ggml_reshape_3d(ctx0, v, n_embd_head_v, n_head_v, v->ne[1]);
    }
    return { q, k, v };
}
