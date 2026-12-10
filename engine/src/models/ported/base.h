#pragma once

// Models of llama.cpp (https://github.com/ggml-org/llama.cpp, MIT) that came after this engine's snapshot of it.
//
// llama.cpp has since moved each model into a class of its own, on a graph builder that has also changed. The files in
// this folder are llama.cpp's, nearly as they are; this header is what they are written against: llama.cpp's
// llama_model_base over this engine's llama_model, and its graph builder over this engine's. See docs/upstream.md.

#include "../../llama-graph.h"
#include "../../llama-impl.h"
#include "../../llama-model.h"
#include "../../llama-model-loader.h"

#include <cmath>
#include <functional>
#include <map>
#include <memory>

struct llama_rope_params {
    int32_t n_rot      = 0; // 0 if the layer has no RoPE
    int32_t type       = LLAMA_ROPE_TYPE_NONE;
    int32_t n_ctx_orig = 0;

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;

    ggml_tensor * factors = nullptr;
};

struct llm_graph_context_ported;

struct llama_model_base {
    explicit llama_model_base(llama_model & model);
    virtual ~llama_model_base() = default;

    llama_model & model;

    llm_type                 & type;
    llm_arch                 & arch;
    llama_hparams            & hparams;
    llama_vocab              & vocab;
    std::vector<llama_layer> & layers;

    ggml_tensor *& tok_embd;
    ggml_tensor *& tok_norm;
    ggml_tensor *& tok_norm_b;
    ggml_tensor *& output;
    ggml_tensor *& output_b;
    ggml_tensor *& output_norm;
    ggml_tensor *& output_norm_b;
    ggml_tensor *& per_layer_tok_embd;
    ggml_tensor *& per_layer_model_proj;
    ggml_tensor *& per_layer_proj_norm;
    ggml_tensor *& dense_2_out_layers;
    ggml_tensor *& dense_2_out_layers_b;
    ggml_tensor *& dense_3_out_layers;
    ggml_tensor *& hrm_z_l_init;
    ggml_tensor *& value_embd;
    ggml_tensor *& res_scale_in;
    ggml_tensor *& res_scale_in_b;

    const LLM_TN tn;

    static constexpr int TENSOR_DUPLICATED      = llama_model_loader::TENSOR_DUPLICATED;
    static constexpr int TENSOR_NOT_REQUIRED    = llama_model_loader::TENSOR_NOT_REQUIRED;
    static constexpr int TENSOR_SKIP            = llama_model_loader::TENSOR_SKIP;
    static constexpr int TENSOR_SKIP_IF_VIRTUAL = llama_model_loader::TENSOR_SKIP_IF_VIRTUAL;
    static constexpr int TENSOR_READ_LAZY       = 0; // this engine's loader decides what is read lazily
    static constexpr int TENSOR_NO_SCALE        = 0;

    // this engine's loader leaves the MTP block of these models out
    struct nextn_flags_t { int trunk; int mtp; };
    static nextn_flags_t nextn_flags(const llama_model_loader &) { return { 0, TENSOR_SKIP }; }

    // llama_model::load_tensors sets it for load_arch_tensors
    std::function<ggml_tensor *(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags)> create;

    ggml_tensor * create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
        return create(tn, ne, flags);
    }
    ggml_tensor * create_tensor(llama_model_loader &, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
        return create(tn, ne, flags);
    }

    // try merged gate_up_exps first, fall back to separate gate and up
    void create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd, int64_t n_ff, int64_t n_expert, int flags);

    // try to load merged qkv first, fall back to separate q, k, v
    void create_tensor_qkv(llama_layer & layer, int bid, int64_t n_embd, int64_t n_embd_q, int64_t n_embd_k, int64_t n_embd_v, int flags);

    // the SWA pattern as one flag per layer, or as a period expanded by set_swa_pattern
    void load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first = false);

    // the RoPE of a layer
    virtual llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const;

    virtual void load_arch_hparams(llama_model_loader & ml) = 0;
    virtual void load_arch_tensors(llama_model_loader & ml) = 0;

    // graph size budget: graph nodes per model tensor
    virtual uint32_t graph_nodes_per_tensor() const { return 8; }

    virtual std::unique_ptr<llm_graph_context_ported> build_arch_graph(const llm_graph_params & params) const = 0;
};

// the class of ARCH for MODEL, or nullptr when ARCH is one of the engine's own (src/llama-model.cpp)
std::unique_ptr<llama_model_base> llama_model_ported(llm_arch arch, llama_model & model);

// llama.cpp's graph builder: its functions by its signatures
struct llm_graph_context_ported : public llm_graph_context {
    using base = llm_graph_context;

    explicit llm_graph_context_ported(const llm_graph_params & params);

    const llama_model & model;
    const llama_model_base & ported;

    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd, float tok_scale = 1.0f) const;

    ggml_tensor * build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const;

    llm_graph_qkv build_qkv(const llama_layer & layer, ggml_tensor * cur, int64_t n_embd_head, int64_t n_head,
            int64_t n_head_kv, int il) const {
        return base::build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
    }

    llm_graph_qkv build_qkv(const llama_layer & layer, ggml_tensor * cur, int64_t n_embd_head_q, int64_t n_head_q,
            int64_t n_embd_head_k, int64_t n_head_k, int64_t n_embd_head_v, int64_t n_head_v, int il, bool reshape = true) const;

    ggml_tensor * build_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * gate, ggml_tensor * gate_b,
            ggml_tensor * down, ggml_tensor * down_b, ggml_tensor * act_scales, llm_ffn_op_type type_op,
            llm_ffn_gate_type type_gate, int il) const {
        return base::build_ffn(cur, up, up_b, nullptr, gate, gate_b, nullptr, down, down_b, nullptr, act_scales, type_op, type_gate, il);
    }

    ggml_tensor * build_moe_ffn(ggml_tensor * cur, ggml_tensor * gate_inp, ggml_tensor * up_exps, ggml_tensor * gate_exps,
            ggml_tensor * down_exps, ggml_tensor * exp_probs_b, int64_t n_expert, int64_t n_expert_used, llm_ffn_op_type type_op,
            bool norm_w, float w_scale, llama_expert_gating_func_type gating_op, int il, ggml_tensor * probs_in = nullptr,
            ggml_tensor * gate_up_exps = nullptr, ggml_tensor * selected_experts_in = nullptr,
            ggml_tensor * post_exp_norm = nullptr, float post_exp_norm_eps = 1e-5f) const {
        return base::build_moe_ffn(cur, gate_inp, up_exps, gate_exps, down_exps, exp_probs_b, n_expert, n_expert_used, type_op,
            norm_w, w_scale, gating_op, il, probs_in, gate_up_exps, nullptr, nullptr, nullptr, 0, 0.0f, 0, post_exp_norm, post_exp_norm_eps, selected_experts_in);
    }

    template <typename Input>
    ggml_tensor * build_attn(Input * inp, ggml_tensor * wo, ggml_tensor * wo_b, ggml_tensor * q_cur, ggml_tensor * k_cur,
            ggml_tensor * v_cur, ggml_tensor * kq_b, ggml_tensor * sinks, ggml_tensor * v_mla, float kq_scale, int il) const {
        return base::build_attn(inp, wo, wo_b, nullptr, q_cur, k_cur, v_cur, kq_b, sinks, v_mla, kq_scale, il);
    }
};

#define LLAMA_LOAD_LOCALS \
    const int     n_layer        = hparams.n_layer;          GGML_UNUSED(n_layer); \
    const int     n_layer_all    = hparams.n_layer_all();    GGML_UNUSED(n_layer_all); \
    const int64_t n_head         = hparams.n_head();         GGML_UNUSED(n_head); \
    const int64_t n_head_kv      = hparams.n_head_kv();      GGML_UNUSED(n_head_kv); \
    const int64_t n_embd         = hparams.n_embd;           GGML_UNUSED(n_embd); \
    const int64_t n_embd_k_gqa   = hparams.n_embd_k_gqa();   GGML_UNUSED(n_embd_k_gqa); \
    const int64_t n_embd_v_gqa   = hparams.n_embd_v_gqa();   GGML_UNUSED(n_embd_v_gqa); \
    const int64_t n_embd_head_k  = hparams.n_embd_head_k();  GGML_UNUSED(n_embd_head_k); \
    const int64_t n_embd_head_v  = hparams.n_embd_head_v();  GGML_UNUSED(n_embd_head_v); \
    const int64_t n_ff           = hparams.n_ff();           GGML_UNUSED(n_ff); \
    const int64_t n_embd_gqa     = n_embd_v_gqa;             GGML_UNUSED(n_embd_gqa); \
    const int64_t n_vocab        = vocab.n_tokens();         GGML_UNUSED(n_vocab); \
    const int64_t n_token_types  = vocab.n_token_types();    GGML_UNUSED(n_token_types); \
    const int64_t n_rot          = hparams.n_rot();          GGML_UNUSED(n_rot); \
    const int64_t n_expert       = hparams.n_expert;         GGML_UNUSED(n_expert); \
    const int64_t n_expert_used  = hparams.n_expert_used;    GGML_UNUSED(n_expert_used); \
    const int64_t n_ctx_train    = hparams.n_ctx_train;      GGML_UNUSED(n_ctx_train);
