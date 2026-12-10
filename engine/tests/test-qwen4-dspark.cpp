// SPDX-License-Identifier: Apache-2.0
// End-to-end tests for DSpark and DFlash2 speculative decoding on Qwen4 (qwen4exp).

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "llama-model.h"
#include "speculative.h"
#ifdef INFERSD_TEST_WITH_SERVER
#include "chelaserver/decode-probe.h"
#include "server-context.h"
#include <nlohmann/json.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kVocab       = 64;
constexpr int32_t kMaskToken   = 63;
constexpr int32_t kEosToken    = 62;
constexpr int32_t kEmbd        = 64;
constexpr int32_t kTargetLayer = 4;   // 3 GDN recurrent + 1 QSA full-attention
constexpr int32_t kHeadK       = 32;  // Metal FlashAttention supports head_k >= 32
constexpr int32_t kHead        = 2;
constexpr int32_t kHeadKv      = 2;
constexpr int32_t kHcMult      = 4;
constexpr int32_t kHcLowRank   = 16;
constexpr int32_t kExperts     = 4;
constexpr int32_t kExpertUsed  = 2;
constexpr int32_t kFfExp       = 32;
constexpr int32_t kFfShexp     = 32;
constexpr int32_t kSsmConv     = 4;
constexpr int32_t kSsmState    = 16;
constexpr int32_t kSsmGroups   = 2;
constexpr int32_t kSsmDtRank   = 4;
constexpr int32_t kIdxHead     = 2;
constexpr int32_t kIdxDim      = 32;
constexpr int32_t kIdxTopK     = 8;

struct gguf_builder {
    gguf_context * ctx = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = {
            /* .mem_size   = */ 32 * 1024 * 1024,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx) {
            gguf_free(ctx);
        }
        if (gctx) {
            ggml_free(gctx);
        }
    }

    float next_uniform() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t bits = (uint32_t) (rng >> 40);
        return (float) bits / (float) (1u << 24) * 2.0f - 1.0f;
    }

    void add_f32(const std::string & name, std::initializer_list<int64_t> dims, float scale, float offset = 0.0f) {
        int64_t ne[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (int64_t d : dims) {
            ne[n_dims++] = d;
        }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(t, name.c_str());

        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(n * sizeof(float));
        auto * dst = reinterpret_cast<float *>(storage.back().data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = offset + scale * next_uniform();
        }
        t->data = dst;
        gguf_add_tensor(ctx, t);
    }

    void add_i64(const std::string & name, const std::vector<int64_t> & values) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, (int64_t) values.size());
        ggml_set_name(t, name.c_str());

        storage.emplace_back(values.size() * sizeof(int64_t));
        std::memcpy(storage.back().data(), values.data(), values.size() * sizeof(int64_t));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

void add_shared_vocab(gguf_context * ctx, const char * pre) {
    std::vector<std::string> token_storage;
    std::vector<const char *> tokens;
    std::vector<int32_t> types;
    token_storage.reserve(kVocab);
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        if (i == kEosToken) {
            token_storage.push_back("<|im_end|>");
            types.push_back(3);
        } else if (i == kMaskToken) {
            token_storage.push_back("<|MASK|>");
            types.push_back(3);
        } else if (i < 26) {
            token_storage.push_back(std::string(1, (char) ('a' + i)));
            types.push_back(1);
        } else {
            token_storage.push_back("tok" + std::to_string(i));
            types.push_back(1);
        }
        tokens.push_back(token_storage.back().c_str());
    }
    const char * merges[] = { "t o" };

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", pre);
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kEosToken);
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kEosToken);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token", false);
    gguf_set_val_u32(ctx, "tokenizer.ggml.mask_token_id", (uint32_t) kMaskToken);
}

bool write_qwen4exp_gguf(const std::filesystem::path & path) {
    gguf_builder b;
    b.rng = 0x123456789abcdef0ULL;

    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", 256);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", kTargetLayer);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kExpertUsed);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kSsmState * kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", kIdxDim);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", kIdxTopK);
    add_shared_vocab(b.ctx, "qwen4");

    const int64_t hc_dim = (int64_t) kHcMult * kEmbd;
    b.add_f32("token_embd.weight",     { kEmbd, kVocab }, 0.25f);
    b.add_f32("output.weight",         { kEmbd, kVocab }, 0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },        0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kHcLowRank, hc_dim }, 0.08f);

    const int64_t key_dim   = (int64_t) kSsmState * kSsmGroups;
    const int64_t value_dim = (int64_t) kSsmState * kSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    for (int il = 0; il < kTargetLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kHcMult },    0.05f);

        if ((il + 1) % 4 != 0) {
            b.add_f32(p + "attn_qkv.weight",   { kEmbd, conv_dim },    0.08f);
            b.add_f32(p + "attn_gate.weight",  { kEmbd, value_dim },   0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kSsmConv, conv_dim }, 0.1f);
            b.add_f32(p + "ssm_dt.bias",       { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kSsmState },          0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kEmbd },   0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",        { kEmbd, kHeadK * kHead * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",        { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_v.weight",        { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_output.weight",   { kHeadK * kHead, kEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",   { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",   { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight", { kEmbd, kIdxHead * kIdxDim }, 0.08f);
            b.add_f32(p + "indexer.k_proj.weight", { kEmbd, kIdxDim },            0.08f);
            b.add_f32(p + "indexer.q_norm.weight", { kIdxDim },                   0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight", { kIdxDim },                   0.02f, 1.0f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kEmbd, kExperts },           0.1f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kEmbd, kFfExp, kExperts },   0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kFfExp, kEmbd, kExperts },   0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kEmbd },                     0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kEmbd, kFfShexp },           0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kFfShexp, kEmbd },           0.08f);
    }

    return b.write(path);
}

struct drafter_spec {
    bool dspark             = false;
    bool dflash2            = false;
    bool sample_from_anchor = true;
    bool has_confidence     = false;
    float conf_bias         = 0.0f;
    bool with_d2t           = false;
    bool with_joint_rnn     = false;
    bool per_layer_ctx_mix  = false;
    uint32_t block_size     = 4;
    std::vector<int32_t> target_layers = { 1, 2, 4 };
    const char * vocab_pre  = "qwen4";
};

bool write_drafter_gguf(const std::filesystem::path & path, const drafter_spec & spec) {
    gguf_builder b;
    b.rng = 0xfeedfacecafebeefULL;

    constexpr int32_t n_layer = 2;
    constexpr int32_t n_ff = 128;
    constexpr int32_t markov_rank = 16;
    constexpr int32_t selector_rank = 16;
    constexpr int32_t selector_top_k = 4;
    constexpr int32_t conv_kernel = 2;
    constexpr int32_t conv_group = 16;
    const int32_t n_vocab_draft = spec.with_d2t ? 32 : kVocab;

    gguf_set_val_str(b.ctx, "general.architecture", "dflash");
    gguf_set_val_str(b.ctx, "general.name", spec.dspark ? "tiny-dspark" : "tiny-dflash2");
    gguf_set_val_u32(b.ctx, "dflash.context_length", 256);
    gguf_set_val_u32(b.ctx, "dflash.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "dflash.block_count", n_layer);
    gguf_set_val_u32(b.ctx, "dflash.feed_forward_length", n_ff);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "dflash.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "dflash.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "dflash.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "dflash.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "dflash.rope.dimension_count", kHeadK);
    // Degenerate M-RoPE matching real Qwen4 DFlash2 / Qwen3.6 DSpark GGUFs.
    const int32_t rope_sections[4] = { kHeadK / 2, 0, 0, 0 };
    gguf_set_arr_data(b.ctx, "dflash.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "dflash.block_size", spec.block_size);
    gguf_set_arr_data(b.ctx, "dflash.target_layers", GGUF_TYPE_INT32,
            spec.target_layers.data(), spec.target_layers.size());
    gguf_set_val_u32(b.ctx, "dflash.attention.sliding_window", 64);
    const int8_t swa_pat[n_layer] = { 1, 1 };
    gguf_set_arr_data(b.ctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa_pat, n_layer);

    if (spec.dflash2) {
        gguf_set_val_bool(b.ctx, "dflash.attention.causal", true);
        gguf_set_val_u32(b.ctx, "dflash.conv_kernel_size", conv_kernel);
        gguf_set_val_u32(b.ctx, "dflash.conv_group_size", conv_group);
        gguf_set_val_u32(b.ctx, "dflash.selector_rank", selector_rank);
        gguf_set_val_u32(b.ctx, "dflash.selector_top_k", selector_top_k);
        gguf_set_val_f32(b.ctx, "dflash.logit_scale", 1.0f);
    }

    if (spec.dspark) {
        gguf_set_val_bool(b.ctx, "dflash.sample_from_anchor", spec.sample_from_anchor);
        gguf_set_val_bool(b.ctx, "dflash.has_confidence_head", spec.has_confidence);
    }

    add_shared_vocab(b.ctx, spec.vocab_pre);

    if (spec.with_d2t) {
        std::vector<int64_t> d2t(n_vocab_draft);
        for (int32_t i = 0; i < n_vocab_draft; ++i) {
            d2t[i] = (int64_t) (i * 2); // even token IDs in [0, 62]
        }
        b.add_i64("d2t", d2t);
        b.add_f32("output.weight", { kEmbd, n_vocab_draft }, 0.2f);
    }

    if (spec.dspark) {
        b.add_f32("markov_w1.weight", { markov_rank, kVocab }, 0.1f);
        b.add_f32("markov_w2.weight", { markov_rank, n_vocab_draft }, 0.1f);
        b.add_f32("markov_w2.bias",   { n_vocab_draft }, 0.05f);
        if (spec.has_confidence) {
            b.add_f32("conf_proj.weight", { kEmbd + markov_rank, 1 }, 0.01f);
            b.add_f32("conf_proj.bias",   { 1 }, 0.0f, spec.conf_bias);
        }
        if (spec.with_joint_rnn) {
            b.add_f32("joint_proj.weight", { kEmbd + 2 * markov_rank, 3 * markov_rank }, 0.05f);
            b.add_f32("joint_proj.bias",   { 3 * markov_rank }, 0.01f);
        }
    }

    if (spec.dflash2) {
        b.add_f32("selector_predecessor.weight", { selector_rank, kVocab }, 0.1f);
        b.add_f32("selector_successor.weight",   { selector_rank, kVocab }, 0.1f);
        b.add_f32("selector_hidden.weight",      { kEmbd, selector_rank },  0.1f);
    }

    if (!spec.per_layer_ctx_mix) {
        b.add_f32("fc.weight",              { (int64_t) spec.target_layers.size() * kEmbd, kEmbd }, 0.08f);
        b.add_f32("enc.output_norm.weight", { kEmbd }, 0.02f, 1.0f);
    }
    b.add_f32("output_norm.weight", { kEmbd }, 0.02f, 1.0f);

    const int64_t groups = kEmbd / conv_group;
    const int64_t conv_proj_dim = 2 * conv_kernel * groups;
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (spec.dflash2) {
            b.add_f32(p + "attn_conv_base",        { kEmbd, conv_kernel, 2 }, 0.05f, 0.5f);
            b.add_f32(p + "attn_conv_proj.weight", { kEmbd, conv_proj_dim },  0.05f);
            b.add_f32(p + "ffn_conv_base",         { kEmbd, conv_kernel, 2 }, 0.05f, 0.5f);
            b.add_f32(p + "ffn_conv_proj.weight",  { kEmbd, conv_proj_dim },  0.05f);
        }
        b.add_f32(p + "attn_norm.weight",   { kEmbd },               0.02f, 1.0f);
        b.add_f32(p + "attn_q.weight",      { kEmbd, kHeadK * kHead },   0.08f);
        b.add_f32(p + "attn_k.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_v.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
        b.add_f32(p + "attn_output.weight", { kHeadK * kHead, kEmbd },   0.08f);
        b.add_f32(p + "attn_q_norm.weight", { kHeadK },              0.02f, 1.0f);
        b.add_f32(p + "attn_k_norm.weight", { kHeadK },              0.02f, 1.0f);
        b.add_f32(p + "ffn_norm.weight",    { kEmbd },               0.02f, 1.0f);
        b.add_f32(p + "ffn_gate.weight",    { kEmbd, n_ff },         0.08f);
        b.add_f32(p + "ffn_up.weight",      { kEmbd, n_ff },         0.08f);
        b.add_f32(p + "ffn_down.weight",    { n_ff, kEmbd },         0.08f);

        if (spec.per_layer_ctx_mix) {
            b.add_f32(p + "ctx_mix.weight",         { (int64_t) spec.target_layers.size() }, 0.1f, 0.3f);
            b.add_f32(p + "ctx_norm.weight",        { kEmbd },               0.02f, 1.0f);
            b.add_f32(p + "attn_k_ctx.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
            b.add_f32(p + "attn_v_ctx.weight",      { kEmbd, kHeadK * kHeadKv }, 0.08f);
            b.add_f32(p + "attn_k_ctx_norm.weight", { kHeadK },              0.02f, 1.0f);
        }
    }

    return b.write(path);
}

llama_token argmax_logits(llama_context * ctx, int32_t idx) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < kVocab; ++i) {
        if (!std::isfinite(logits[i])) {
            return LLAMA_TOKEN_NULL;
        }
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return (llama_token) best;
}

bool greedy_reference(
        llama_model * model,
        const llama_tokens & prompt,
        int n_gen,
        llama_tokens & out) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return false;
    }

    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(ctx, batch) != 0) {
        llama_batch_free(batch);
        llama_free(ctx);
        return false;
    }

    out.clear();
    llama_token cur = argmax_logits(ctx, batch.n_tokens - 1);
    if (cur == LLAMA_TOKEN_NULL) {
        llama_batch_free(batch);
        llama_free(ctx);
        return false;
    }
    out.push_back(cur);

    llama_pos pos = (llama_pos) prompt.size();
    while ((int) out.size() < n_gen) {
        common_batch_clear(batch);
        common_batch_add(batch, cur, pos++, { 0 }, true);
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            llama_free(ctx);
            return false;
        }
        cur = argmax_logits(ctx, 0);
        if (cur == LLAMA_TOKEN_NULL) {
            llama_batch_free(batch);
            llama_free(ctx);
            return false;
        }
        out.push_back(cur);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    return true;
}

bool run_speculative_case(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t n_gpu_layers,
        const llama_tokens & prompt,
        const llama_tokens & expected,
        bool check_d2t_even,
        bool check_conf_pruning,
        bool check_reject_explicit_pmin,
        int32_t expected_draft_len) {
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = n_gpu_layers;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load draft model\n", label);
        return false;
    }

    // Verify draft-bound calculation keeps rollback planes active even when spec.type == NONE.
    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NONE;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 8;
    sparams.draft.n_min = 0;
    if (common_speculative_draft_bound(sparams) < 8) {
        std::fprintf(stderr, "[%s] common_speculative_draft_bound failed for auto-detected draft\n", label);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = (uint32_t) common_speculative_draft_bound(sparams);
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    if (check_reject_explicit_pmin) {
        auto bad = sparams;
        bad.draft.p_min = 0.5f;
        bad.draft.p_min_explicit = true;
        if (common_speculative * rejected = common_speculative_init(bad, tgt_ctx)) {
            std::fprintf(stderr, "[%s] expected explicit p_min without confidence head to fail\n", label);
            common_speculative_free(rejected);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
    }

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    if (!spec) {
        std::fprintf(stderr, "[%s] common_speculative_init failed\n", label);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
        std::fprintf(stderr, "[%s] prompt decode/process failed\n", label);
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    llama_tokens hist = prompt;
    llama_tokens generated;
    llama_token last = argmax_logits(tgt_ctx, batch.n_tokens - 1);
    generated.push_back(last);

    if (check_conf_pruning) {
        auto high_p = sparams;
        high_p.draft.p_min = 0.9999f;
        high_p.draft.p_min_explicit = true;
        const llama_tokens pruned = common_speculative_draft(spec, high_p, hist, last);
        if (!pruned.empty()) {
            std::fprintf(stderr, "[%s] expected p_min=0.9999 to prune drafts, got %zu\n", label, pruned.size());
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        sparams.draft.p_min = 0.01f;
        sparams.draft.p_min_explicit = true;
    }

    bool saw_expected_len = false;
    while (generated.size() < expected.size()) {
        const llama_tokens draft = common_speculative_draft(spec, sparams, hist, last);
        if ((int32_t) draft.size() == expected_draft_len) {
            saw_expected_len = true;
        }
        if (draft.empty()) {
            std::fprintf(stderr, "[%s] draft returned 0 tokens\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        if (check_d2t_even) {
            for (llama_token tok : draft) {
                if (tok < 0 || tok >= kVocab || (tok % 2) != 0) {
                    std::fprintf(stderr, "[%s] d2t token %d outside expected subset\n", label, (int) tok);
                    llama_batch_free(batch);
                    common_speculative_free(spec);
                    llama_free(tgt_ctx);
                    llama_model_free(dft_model);
                    return false;
                }
            }
        }

        const llama_pos base_pos = (llama_pos) hist.size();
        common_batch_clear(batch);
        common_batch_add(batch, last, base_pos, { 0 }, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            common_batch_add(batch, draft[i], base_pos + 1 + (llama_pos) i, { 0 }, true);
        }
        if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
            std::fprintf(stderr, "[%s] verify decode/process failed\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }

        // Greedy verification & rollback on Qwen4 recurrent planes.
        hist.push_back(last);
        llama_token next_last = LLAMA_TOKEN_NULL;
        size_t n_acc = 0;
        for (size_t i = 0; i <= draft.size(); ++i) {
            const llama_token tok = argmax_logits(tgt_ctx, (int32_t) i);
            if (tok == LLAMA_TOKEN_NULL) {
                std::fprintf(stderr, "[%s] non-finite logits during verify\n", label);
                llama_batch_free(batch);
                common_speculative_free(spec);
                llama_free(tgt_ctx);
                llama_model_free(dft_model);
                return false;
            }
            if (generated.size() < expected.size()) {
                generated.push_back(tok);
            }
            next_last = tok;
            if (i < draft.size() && draft[i] == tok) {
                hist.push_back(tok);
                ++n_acc;
            } else {
                break;
            }
        }
        if (!llama_memory_seq_rm(llama_get_memory(tgt_ctx), 0, (llama_pos) hist.size(), -1)) {
            std::fprintf(stderr, "[%s] target recurrent rollback failed\n", label);
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
        common_speculative_accept(spec, (uint16_t) n_acc);
        last = next_last;
    }

    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);

    if (!saw_expected_len) {
        std::fprintf(stderr, "[%s] never observed expected draft length %d\n", label, expected_draft_len);
        return false;
    }
    if (generated != expected) {
        std::fprintf(stderr, "[%s] greedy parity mismatch!\n", label);
        for (size_t i = 0; i < expected.size(); ++i) {
            if (generated[i] != expected[i]) {
                std::fprintf(stderr, "  idx %zu: got %d expected %d\n", i, (int) generated[i], (int) expected[i]);
                break;
            }
        }
        return false;
    }

    std::printf("[PASS] %s (parity=%zu/%zu tokens, draft_len=%d)\n",
            label, generated.size(), expected.size(), expected_draft_len);
    return true;
}

bool test_ngram_and_paired_dispatch(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t n_gpu_layers) {
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.n_gpu_layers = n_gpu_layers;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load draft model\n", label);
        return false;
    }

    if (common_speculative_paired_type(dft_model) != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
        std::fprintf(stderr, "[%s] expected resolved paired type draft-dflash2\n", label);
        llama_model_free(dft_model);
        return false;
    }

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    sparams.ngram_simple.size_n = 2;
    sparams.ngram_simple.size_m = 4;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 8;
    sparams.draft.n_min = 0;

    if (common_speculative_draft_bound(sparams) < 8) {
        std::fprintf(stderr, "[%s] expected draft bound >= 8 for ngram+paired\n", label);
        llama_model_free(dft_model);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = (uint32_t) common_speculative_draft_bound(sparams);
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    if (!spec || !common_speculative_has_paired(spec)) {
        std::fprintf(stderr, "[%s] failed to init combined ngram+paired speculative decoder\n", label);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    // Prompt has length > size_n + size_m + 1 and contains bigram (5, 11) followed by (17, 23, 29, 35),
    // then repeats 5 so last=11 hits ngram-simple first.
    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29, 35, 41, 5 };
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    if (llama_decode(tgt_ctx, batch) != 0 || !common_speculative_process(spec, batch, 0)) {
        std::fprintf(stderr, "[%s] prompt decode/process failed\n", label);
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    const llama_tokens from_ngram = common_speculative_draft(spec, sparams, prompt, 11);
    const llama_tokens expected_ngram = { 17, 23, 29, 35 };
    if (from_ngram != expected_ngram) {
        std::fprintf(stderr, "[%s] expected ngram-simple to draft before paired fallback (got %zu tokens)\n",
                label, from_ngram.size());
        llama_batch_free(batch);
        common_speculative_free(spec);
        llama_free(tgt_ctx);
        llama_model_free(dft_model);
        return false;
    }

    // Unseen tail token 31 misses ngram-simple and falls back to DFlash2; also check adaptive n_max shortening.
    for (int32_t want_len : { 1, 2, 3 }) {
        auto limited = sparams;
        limited.draft.n_max = want_len;
        const llama_tokens from_paired = common_speculative_draft(spec, limited, prompt, 31);
        if ((int32_t) from_paired.size() != want_len) {
            std::fprintf(stderr, "[%s] expected paired fallback draft of length %d, got %zu\n",
                    label, want_len, from_paired.size());
            llama_batch_free(batch);
            common_speculative_free(spec);
            llama_free(tgt_ctx);
            llama_model_free(dft_model);
            return false;
        }
    }

    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);
    std::printf("[PASS] %s (ngram-first + paired fallback + adaptive n_max)\n", label);
    return true;
}

bool test_draft_device_selection(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path) {
    // Emulate --spec-draft-device none: empty device list (null-terminated) with no GPU offload.
    ggml_backend_dev_t no_gpu[1] = { nullptr };
    llama_model_params mparams_dft = llama_model_default_params();
    mparams_dft.devices = no_gpu;
    mparams_dft.n_gpu_layers = 0;

    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), mparams_dft);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load CPU-only draft model\n", label);
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 128;
    cparams.n_batch   = 64;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = 4;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;

    llama_context * tgt_ctx = llama_init_from_model(tgt_model, cparams);
    if (!tgt_ctx) {
        std::fprintf(stderr, "[%s] failed to create target context\n", label);
        llama_model_free(dft_model);
        return false;
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto borrowed_needs_non_cpu = [&](const ggml_tensor * t) {
        if (!t || !t->buffer) {
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        return !cpu_dev || !ggml_backend_dev_supports_buft(cpu_dev, buft);
    };
    const bool expect_reject_cpu_only_draft =
            borrowed_needs_non_cpu(tgt_model->tok_embd) || borrowed_needs_non_cpu(tgt_model->output);

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_NONE;
    sparams.draft.mparams.path = dft_path.string();
    sparams.draft.model = dft_model;
    sparams.draft.n_max = 4;
    sparams.draft.cparams = llama_context_default_params();
    sparams.draft.cparams.n_ctx = 128;
    sparams.draft.cparams.n_batch = 64;
    sparams.draft.cparams.n_ubatch = 64;
    sparams.draft.cparams.n_threads = 2;
    sparams.draft.cparams.n_threads_batch = 2;

    common_speculative * spec = common_speculative_init(sparams, tgt_ctx);
    const bool ok = expect_reject_cpu_only_draft ? (spec == nullptr) : (spec != nullptr);
    if (!ok) {
        std::fprintf(stderr, "[%s] unexpected result for CPU-only draft with %s borrowed weights\n",
                label, expect_reject_cpu_only_draft ? "non-CPU" : "CPU-accessible");
    } else {
        std::printf("[PASS] %s (cpu-only draft %s)\n",
                label, expect_reject_cpu_only_draft ? "rejected for non-CPU borrowed weight" : "accepted for CPU-accessible borrowed weight");
    }

    common_speculative_free(spec);
    llama_free(tgt_ctx);
    llama_model_free(dft_model);
    return ok;
}

#ifdef INFERSD_TEST_WITH_SERVER
struct server_runner {
    server_context server;
    std::thread    worker;
    bool           loaded = false;

    explicit server_runner(common_params & params) {
        loaded = server.load_model(params);
        if (loaded) {
            worker = std::thread([this] { server.start_loop(); });
        }
    }

    ~server_runner() {
        if (worker.joinable()) {
            server.terminate();
            worker.join();
        }
    }
};

struct server_completion {
    bool         ok = false;
    llama_tokens tokens;
    int32_t      draft_n = 0;
    int32_t      draft_n_accepted = 0;
};

server_completion run_server_completion(
        server_context & server,
        const common_params_speculative & spec_params,
        const llama_tokens & prompt,
        int n_predict) {
    server_completion out;
    auto reader = server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(prompt, false);
    task.params.n_predict = n_predict;
    task.params.stream = false;
    task.params.return_tokens = true;
    task.params.sampling.temp = 0.0f;
    task.params.sampling.ignore_eos = true;
    task.params.speculative = spec_params;
    reader.post_task(std::move(task));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    const auto result = reader.next([&] { return std::chrono::steady_clock::now() >= deadline; });
    if (!result || result->is_error()) {
        return out;
    }
    const auto * done = dynamic_cast<const server_task_result_cmpl_final *>(result.get());
    if (!done) {
        return out;
    }
    out.ok = true;
    out.tokens = done->tokens;
    out.draft_n = done->timings.draft_n;
    out.draft_n_accepted = done->timings.draft_n_accepted;
    return out;
}

common_params make_server_params(const std::filesystem::path & tgt_path, int32_t ngl) {
    common_params params;
    params.model.path = tgt_path.string();
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.n_parallel = 1;
    params.n_gpu_layers = ngl;
    params.cpuparams.n_threads = 2;
    params.cpuparams_batch.n_threads = 2;
    params.n_ctx_checkpoints = 0;
    params.cache_ram_mib = 0;
    params.warmup = false;
    params.fit_params = false;
    return params;
}

bool test_server_slot_ngram_paired_adapt(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    const llama_tokens prompt_miss = { 1, 5, 11, 17, 23, 29 };
    const int n_predict_adapt = 48;

    // Plain server reference for greedy parity.
    common_params plain_params = make_server_params(tgt_path, ngl);
    plain_params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    server_runner plain(plain_params);
    if (!plain.loaded) {
        std::fprintf(stderr, "[%s] failed to load plain server\n", label);
        return false;
    }
    const server_completion base = run_server_completion(plain.server, plain_params.speculative, prompt_miss, n_predict_adapt);
    if (!base.ok || (int) base.tokens.size() != n_predict_adapt) {
        std::fprintf(stderr, "[%s] plain server completion failed (got %zu tokens)\n", label, base.tokens.size());
        return false;
    }

    // 1. Combined ngram-simple + DFlash2: n-gram misses on a large size_n, so paired fallback runs
    // through server_slot's adaptive policy (choose, on_plain, on_block across lengths 0..block_limit).
    common_params combined_params = make_server_params(tgt_path, ngl);
    combined_params.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    combined_params.speculative.ngram_simple.size_n = 16;
    combined_params.speculative.ngram_simple.size_m = 4;
    combined_params.speculative.draft.mparams.path = dft_path.string();
    combined_params.speculative.draft.n_gpu_layers = ngl;
    combined_params.speculative.draft.n_max = 8; // exceeds DFlash2 block_limit (3)
    combined_params.speculative.draft.n_min = 0;
    combined_params.speculative.draft.p_min = 0.0f;

    server_runner combined(combined_params);
    if (!combined.loaded) {
        std::fprintf(stderr, "[%s] failed to load combined ngram+paired server\n", label);
        return false;
    }
    const common_speculative_adapt * adapt = combined.server.get_speculative_adapt(0);
    if (!adapt || !common_speculative_has_paired(combined.server.get_speculative(0))) {
        std::fprintf(stderr, "[%s] server slot did not enable adaptive policy for ngram+paired\n", label);
        return false;
    }

    const server_completion got = run_server_completion(combined.server, combined_params.speculative, prompt_miss, n_predict_adapt);
    if (!got.ok || got.tokens != base.tokens) {
        std::fprintf(stderr, "[%s] ngram+paired adaptive completion mismatch (ok=%d got=%zu want=%zu)\n",
                label, got.ok ? 1 : 0, got.tokens.size(), base.tokens.size());
        return false;
    }
    // DFlash2 block_limit is 3 -> adaptive bursts cover lengths 0, 1, 2, 3 (4 buckets, bounded at 3).
    if (adapt->c_len.size() != 4 ||
            adapt->c_len[0] <= 0 || adapt->c_len[1] <= 0 || adapt->c_len[2] <= 0 || adapt->c_len[3] <= 0) {
        std::fprintf(stderr, "[%s] expected server slot spec_adapt to measure lengths 0..3 (size=%zu)\n",
                label, adapt->c_len.size());
        return false;
    }

    // 2. N-gram priority preserved over paired fallback in server_slot, and n-gram hits do not record
    // into spec_adapt: a prompt containing every vocab token 0..63 at indices 1..64 guarantees a
    // size_n=1, size_m=4 ngram-simple hit (4 tokens > DFlash2 block_limit=3) on the first decode step
    // (n_predict=6 leaves n_remaining=5 -> n_draft_max=4 after prefill).
    llama_tokens prompt_hit;
    prompt_hit.reserve(69);
    prompt_hit.push_back(kMaskToken);
    for (int32_t tok = 0; tok < kVocab; ++tok) {
        prompt_hit.push_back(tok);
    }
    prompt_hit.push_back(1);
    prompt_hit.push_back(2);
    prompt_hit.push_back(3);
    prompt_hit.push_back(4);

    const server_completion base_hit = run_server_completion(plain.server, plain_params.speculative, prompt_hit, 6);
    if (!base_hit.ok || base_hit.tokens.size() != 6) {
        std::fprintf(stderr, "[%s] plain server hit-prompt completion failed\n", label);
        return false;
    }

    common_params prio_params = make_server_params(tgt_path, ngl);
    prio_params.speculative.type = COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    prio_params.speculative.ngram_simple.size_n = 1;
    prio_params.speculative.ngram_simple.size_m = 4;
    prio_params.speculative.draft.mparams.path = dft_path.string();
    prio_params.speculative.draft.n_gpu_layers = ngl;
    prio_params.speculative.draft.n_max = 8;
    prio_params.speculative.draft.n_min = 0;

    server_runner prio(prio_params);
    if (!prio.loaded) {
        std::fprintf(stderr, "[%s] failed to load ngram-priority server\n", label);
        return false;
    }
    const common_speculative_adapt * prio_adapt = prio.server.get_speculative_adapt(0);
    if (!prio_adapt) {
        std::fprintf(stderr, "[%s] ngram-priority server slot missing spec_adapt\n", label);
        return false;
    }
    const server_completion got_hit = run_server_completion(prio.server, prio_params.speculative, prompt_hit, 6);
    if (!got_hit.ok || got_hit.tokens != base_hit.tokens) {
        std::fprintf(stderr, "[%s] ngram-priority completion mismatch\n", label);
        return false;
    }
    // On step 1 (n_remaining=5 -> cap=4), ngram-simple runs before spec_adapt (whose first warm-up
    // length is 0) and drafts 4 tokens (> DFlash2's block_limit=3). N-gram blocks must never populate
    // paired draft length buckets (c_len[1..]).
    if (got_hit.draft_n != 4) {
        std::fprintf(stderr, "[%s] expected ngram-simple priority to draft 4 tokens, got draft_n=%d\n",
                label, got_hit.draft_n);
        return false;
    }
    for (size_t i = 1; i < prio_adapt->c_len.size(); ++i) {
        if (prio_adapt->c_len[i] != 0) {
            std::fprintf(stderr, "[%s] n-gram hits unexpectedly recorded into spec_adapt[%zu]=%d\n",
                    label, i, prio_adapt->c_len[i]);
            return false;
        }
    }

    std::printf("[PASS] %s (server slot ngram priority + paired adaptive lengths 0..3: %d/%d/%d/%d)\n",
            label, adapt->c_len[0], adapt->c_len[1], adapt->c_len[2], adapt->c_len[3]);
    return true;
}

bool test_server_slot_draft_ngl(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path) {
    // Regression for F6: --gpu-layers 0 --spec-draft-ngl all (-2) must pass -2 to the draft loader
    // rather than substituting the target's n_gpu_layers (0).
    common_params params = make_server_params(tgt_path, /*ngl=*/0);
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = -2; // "all"
    params.speculative.draft.n_max = 3;

    server_runner run(params);
    if (!run.loaded) {
        std::fprintf(stderr, "[%s] failed to load server with target ngl=0 and draft ngl=all (-2)\n", label);
        return false;
    }
    const llama_model * dft = params.speculative.draft.model;
    if (!dft || dft->layers.empty()) {
        std::fprintf(stderr, "[%s] draft model missing layers after load\n", label);
        return false;
    }
    const bool has_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    bool dft_has_gpu_tensor = false;
    for (const auto & entry : dft->tensors_by_name) {
        const ggml_tensor * t = entry.second;
        if (!t || !t->buffer) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dft_has_gpu_tensor = true;
            break;
        }
    }
    if (has_gpu && !dft_has_gpu_tensor) {
        std::fprintf(stderr, "[%s] expected draft ngl=all (-2) to place draft tensors on GPU even with target ngl=0\n",
                label);
        return false;
    }
    const server_completion got = run_server_completion(run.server, params.speculative, { 1, 5, 11, 17, 23, 29 }, 8);
    if (!got.ok || got.tokens.size() != 8) {
        std::fprintf(stderr, "[%s] completion failed with target ngl=0 and draft ngl=all (-2)\n", label);
        return false;
    }
    std::printf("[PASS] %s (target ngl=0, draft ngl=-2 -> dft_gpu_tensor=%d)\n",
            label, dft_has_gpu_tensor ? 1 : 0);
    return true;
}

bool test_server_completion_dflash2_p_min(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F8: request-level "speculative.p_min" on /completion must set p_min_explicit
    // so DFlash2 honors per-request confidence thresholds while default/null requests keep proposing.
    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    const int n_predict = 12;

    common_params plain_params = make_server_params(tgt_path, ngl);
    plain_params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    server_runner plain(plain_params);
    if (!plain.loaded) {
        std::fprintf(stderr, "[%s] failed to load plain server\n", label);
        return false;
    }
    const server_completion base = run_server_completion(plain.server, plain_params.speculative, prompt, n_predict);
    if (!base.ok || (int) base.tokens.size() != n_predict) {
        std::fprintf(stderr, "[%s] plain server baseline failed\n", label);
        return false;
    }

    common_params params = make_server_params(tgt_path, ngl);
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = ngl;
    params.speculative.draft.n_max = 3;
    params.speculative.draft.n_min = 3; // fix length so adaptive length-0 does not mask request p_min
    // Leave default p_min = 0.75f with p_min_explicit = false, matching CLI without --spec-draft-p-min.
    params.speculative.draft.p_min = 0.75f;
    params.speculative.draft.p_min_explicit = false;

    server_runner run(params);
    if (!run.loaded) {
        std::fprintf(stderr, "[%s] failed to load DFlash2 server\n", label);
        return false;
    }

    server_routes routes(params, run.server);
    routes.update_meta(run.server);

    const auto post_cmpl = [&](const nlohmann::json & extra, llama_tokens & out_tokens, int & out_draft_n) -> bool {
        nlohmann::json body = {
            { "prompt",        prompt },
            { "n_predict",     n_predict },
            { "temperature",   0.0 },
            { "ignore_eos",    true },
            { "stream",        false },
            { "return_tokens", true },
        };
        for (auto it = extra.begin(); it != extra.end(); ++it) {
            body[it.key()] = it.value();
        }
        const auto never_stop = []() { return false; };
        server_http_req req { {}, {}, "/completion", "", body.dump(), {}, never_stop };
        auto res = routes.post_completions(req);
        if (!res || res->status != 200 || res->is_stream()) {
            std::fprintf(stderr, "[%s] /completion failed (status=%d)\n", label, res ? res->status : -1);
            return false;
        }
        const auto parsed = nlohmann::json::parse(res->data);
        out_tokens = parsed.at("tokens").get<llama_tokens>();
        out_draft_n = parsed.at("timings").value("draft_n", 0);
        return true;
    };

    llama_tokens toks_default, toks_null, toks_high, toks_zero;
    int draft_default = -1, draft_null = -1, draft_high = -1, draft_zero = -1;
    if (!post_cmpl(nlohmann::json::object(), toks_default, draft_default) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", nullptr}}, toks_null, draft_null) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", 1.0}}, toks_high, draft_high) ||
            !post_cmpl(nlohmann::json{{"speculative.p_min", 0.0}}, toks_zero, draft_zero)) {
        return false;
    }

    if (toks_default != base.tokens || toks_null != base.tokens ||
            toks_high != base.tokens || toks_zero != base.tokens) {
        std::fprintf(stderr, "[%s] completion token mismatch against greedy baseline\n", label);
        return false;
    }
    if (draft_default <= 0 || draft_null <= 0 || draft_zero <= 0) {
        std::fprintf(stderr, "[%s] expected DFlash2 proposals for default/null/0.0 p_min (got %d/%d/%d)\n",
                label, draft_default, draft_null, draft_zero);
        return false;
    }
    if (draft_high != 0) {
        std::fprintf(stderr, "[%s] expected request speculative.p_min=1.0 to suppress DFlash2 proposals, got draft_n=%d\n",
                label, draft_high);
        return false;
    }

    std::printf("[PASS] %s (/completion DFlash2 draft_n: default=%d null=%d p_min=1.0->%d p_min=0.0->%d)\n",
            label, draft_default, draft_null, draft_high, draft_zero);
    return true;
}

bool test_server_paired_decode_probe(
        const char * label,
        const std::filesystem::path & tgt_path,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F10: --ssd-decode-probe with a paired drafter must ingest features across all
    // verified batch widths (n_rows >= 2) while keeping n_rows=1 plain and maintaining draft cache continuity.
    common_params params = make_server_params(tgt_path, ngl);
    params.n_ctx = 256;
    params.n_batch = 64;
    params.n_ubatch = 64;
    params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
    params.speculative.draft.mparams.path = dft_path.string();
    params.speculative.draft.n_gpu_layers = ngl;
    params.speculative.draft.n_max = 3;
    params.speculative.draft.n_min = 0;

    server_context ctx_server;
    std::string probe_json;
    const int rc = server_decode_probe(ctx_server, params, &probe_json);
    if (rc != 0) {
        std::fprintf(stderr, "[%s] server_decode_probe returned %d\n", label, rc);
        return false;
    }
    const auto parsed = nlohmann::json::parse(probe_json);
    if (parsed.value("version", 0) != 1 || parsed.value("steps", 0) != 8 ||
            !parsed.contains("rows") || parsed.at("rows").size() != 4 ||
            !parsed.contains("draft") || !parsed.at("draft").is_object()) {
        std::fprintf(stderr, "[%s] unexpected probe JSON shape: %s\n", label, probe_json.c_str());
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        const auto & row = parsed.at("rows").at(i);
        if (row.value("rows", 0) != i + 1 || row.value("dense_ms", -1.0) < 0.0) {
            std::fprintf(stderr, "[%s] invalid probe row %d: %s\n", label, i, row.dump().c_str());
            return false;
        }
    }

    // N_PROMPT (32) + N_DECODE_WARM_UP (6) + (N_WARM_UP + N_MEASURED) (10) * (1 + 2 + 3 + 4) = 138 ingested tokens total.
    const size_t expected_ingested = 32 + 6 + 10 * (1 + 2 + 3 + 4);
    const size_t got_ingested = common_speculative_paired_ingested_tokens(ctx_server.get_speculative(0));
    if (got_ingested != expected_ingested) {
        std::fprintf(stderr, "[%s] expected paired decode probe to ingest %zu tokens, got %zu\n",
                label, expected_ingested, got_ingested);
        return false;
    }

    std::printf("[PASS] %s (rows=1..4, ingested=%zu tokens, d1=%.3f d2=%.3f d3=%.3f d4=%.3f draft=%.3f ms)\n",
            label, got_ingested,
            parsed.at("rows").at(0).at("dense_ms").get<double>(),
            parsed.at("rows").at(1).at("dense_ms").get<double>(),
            parsed.at("rows").at(2).at("dense_ms").get<double>(),
            parsed.at("rows").at(3).at("dense_ms").get<double>(),
            parsed.at("draft").at("dense_ms").get<double>());
    return true;
}
#endif

bool test_multiseq_layer_inp_order(
        const char * label,
        llama_model * tgt_model,
        const std::filesystem::path & dft_path,
        int32_t ngl) {
    // Regression for F7: hybrid multi-sequence batches with unequal lengths (including rows without
    // logits) must preserve original batch row order in captured layer inputs before and after
    // output_reorder(), and feed identical features to paired drafters as single-sequence decodes.
    const std::vector<int32_t> taps = { 1, 3, 4 };
    const llama_tokens seq0 = { 1, 5, 11 };
    const llama_tokens seq1 = { 29 };

    auto make_ctx = [&](uint32_t n_seq_max) -> llama_context * {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 128;
        cp.n_batch = 32;
        cp.n_ubatch = 32;
        cp.n_seq_max = n_seq_max;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        llama_context * c = llama_init_from_model(tgt_model, cp);
        if (c) {
            for (int32_t il : taps) {
                llama_set_embeddings_layer_inp(c, (uint32_t) il, true);
            }
        }
        return c;
    };

    const auto capture_single = [&](const llama_tokens & toks, std::vector<std::vector<float>> & out_rows) -> bool {
        llama_context * c = make_ctx(1);
        if (!c) {
            return false;
        }
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        const int rc = llama_decode(c, b);
        if (rc == 0) {
            llama_synchronize(c);
            out_rows.resize(taps.size());
            for (size_t t = 0; t < taps.size(); ++t) {
                const float * ptr = llama_get_embeddings_layer_inp(c, (uint32_t) taps[t]);
                if (!ptr) {
                    llama_batch_free(b);
                    llama_free(c);
                    return false;
                }
                out_rows[t].assign(ptr, ptr + toks.size() * (size_t) kEmbd);
            }
        }
        llama_batch_free(b);
        llama_free(c);
        return rc == 0;
    };

    std::vector<std::vector<float>> ref0, ref1;
    if (!capture_single(seq0, ref0) || !capture_single(seq1, ref1)) {
        std::fprintf(stderr, "[%s] failed single-sequence reference capture\n", label);
        return false;
    }

    auto check_rows = [&](llama_context * c, const char * phase, const std::vector<std::pair<int, int>> & mapping) -> bool {
        for (size_t t = 0; t < taps.size(); ++t) {
            const float * got = llama_get_embeddings_layer_inp(c, (uint32_t) taps[t]);
            if (!got) {
                std::fprintf(stderr, "[%s] %s missing layer_inp[%d]\n", label, phase, taps[t]);
                return false;
            }
            for (size_t row = 0; row < mapping.size(); ++row) {
                const int seq = mapping[row].first;
                const int pos = mapping[row].second;
                const float * want = (seq == 0 ? ref0[t].data() : ref1[t].data()) + (size_t) pos * kEmbd;
                float max_diff = 0.0f;
                for (int k = 0; k < kEmbd; ++k) {
                    max_diff = std::max(max_diff, std::fabs(got[row * (size_t) kEmbd + k] - want[k]));
                }
                if (max_diff > 1e-3f) {
                    std::fprintf(stderr, "[%s] %s layer %d row %zu (seq=%d pos=%d) max_diff=%g\n",
                            label, phase, taps[t], row, seq, pos, (double) max_diff);
                    return false;
                }
            }
        }
        return true;
    };

    llama_context * multi = make_ctx(2);
    if (!multi) {
        std::fprintf(stderr, "[%s] failed to init multi-seq context\n", label);
        return false;
    }

    // Case A: grouped unequal lengths [seq0@0 (no logit), seq0@1 (no logit), seq0@2 (logit), seq1@0 (logit)].
    // Hybrid split_equal executes ubatch0=[0,3] then ubatch1=[1,2], and out_ids=[3,2] triggers output_reorder().
    {
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, seq0[0], 0, { 0 }, false);
        common_batch_add(b, seq0[1], 1, { 0 }, false);
        common_batch_add(b, seq0[2], 2, { 0 }, true);
        common_batch_add(b, seq1[0], 0, { 1 }, true);
        const std::vector<std::pair<int, int>> expected_map = { {0, 0}, {0, 1}, {0, 2}, {1, 0} };

        if (llama_decode(multi, b) != 0) {
            std::fprintf(stderr, "[%s] grouped multi-seq decode failed\n", label);
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        llama_synchronize(multi);
        if (!check_rows(multi, "grouped-before-reorder", expected_map)) {
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        // Trigger output_reorder() via logits lookup and ensure embd_layer_inp rows stay untouched.
        if (!llama_get_logits_ith(multi, 2) || !llama_get_logits_ith(multi, 3)) {
            std::fprintf(stderr, "[%s] missing logits for grouped multi-seq batch\n", label);
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        if (!check_rows(multi, "grouped-after-reorder", expected_map)) {
            llama_batch_free(b);
            llama_free(multi);
            return false;
        }
        llama_batch_free(b);
    }

    // Case B: interleaved unequal lengths + end-to-end paired drafter parity for both sequences.
    llama_memory_clear(llama_get_memory(multi), true);

    llama_model_params dmparams = llama_model_default_params();
    dmparams.n_gpu_layers = ngl;
    llama_model * dft_model = llama_model_load_from_file(dft_path.string().c_str(), dmparams);
    if (!dft_model) {
        std::fprintf(stderr, "[%s] failed to load DFlash2 draft model\n", label);
        llama_free(multi);
        return false;
    }

    auto make_spec = [&](llama_context * tgt_c) -> common_speculative * {
        common_params_speculative sp;
        sp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
        sp.draft.model = dft_model;
        sp.draft.n_max = 3;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        sp.draft.cparams = llama_context_default_params();
        sp.draft.cparams.n_ctx = 128;
        sp.draft.cparams.n_batch = 32;
        sp.draft.cparams.n_ubatch = 32;
        sp.draft.cparams.n_threads = 2;
        sp.draft.cparams.n_threads_batch = 2;
        return common_speculative_init(sp, tgt_c);
    };

    auto draft_single = [&](const llama_tokens & toks, llama_token anchor, llama_tokens & out) -> bool {
        llama_context * c = make_ctx(1);
        common_speculative * sp = c ? make_spec(c) : nullptr;
        if (!c || !sp) {
            common_speculative_free(sp);
            llama_free(c);
            return false;
        }
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        bool good = llama_decode(c, b) == 0 && common_speculative_process(sp, b, 0);
        if (good) {
            common_params_speculative dp;
            dp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
            dp.draft.n_max = 3;
            dp.draft.n_min = 0;
            dp.draft.p_min = 0.0f;
            out = common_speculative_draft(sp, dp, toks, anchor);
        }
        llama_batch_free(b);
        common_speculative_free(sp);
        llama_free(c);
        return good && !out.empty();
    };

    llama_tokens want_draft0, want_draft1;
    if (!draft_single(seq0, 7, want_draft0) || !draft_single(seq1, 9, want_draft1)) {
        std::fprintf(stderr, "[%s] single-sequence paired draft baseline failed\n", label);
        llama_model_free(dft_model);
        llama_free(multi);
        return false;
    }

    common_speculative * spec0 = make_spec(multi);
    common_speculative * spec1 = make_spec(multi);
    bool ok = spec0 != nullptr && spec1 != nullptr;
    if (ok) {
        llama_batch b = llama_batch_init(4, 0, 1);
        common_batch_add(b, seq0[0], 0, { 0 }, false);
        common_batch_add(b, seq1[0], 0, { 1 }, true);
        common_batch_add(b, seq0[1], 1, { 0 }, false);
        common_batch_add(b, seq0[2], 2, { 0 }, true);
        const std::vector<std::pair<int, int>> interleaved_map = { {0, 0}, {1, 0}, {0, 1}, {0, 2} };

        ok = llama_decode(multi, b) == 0;
        if (ok) {
            llama_synchronize(multi);
            ok = check_rows(multi, "interleaved", interleaved_map)
              && common_speculative_process(spec0, b, 0)
              && common_speculative_process(spec1, b, 1);
        }
        if (ok) {
            common_params_speculative dp;
            dp.type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
            dp.draft.n_max = 3;
            dp.draft.n_min = 0;
            dp.draft.p_min = 0.0f;
            const llama_tokens got_draft0 = common_speculative_draft(spec0, dp, seq0, 7);
            const llama_tokens got_draft1 = common_speculative_draft(spec1, dp, seq1, 9);
            if (got_draft0 != want_draft0 || got_draft1 != want_draft1) {
                std::fprintf(stderr, "[%s] multi-seq paired drafts diverged from single-seq baselines\n", label);
                ok = false;
            }
        }
        llama_batch_free(b);
    }

    common_speculative_free(spec1);
    common_speculative_free(spec0);
    llama_model_free(dft_model);
    llama_free(multi);
    if (ok) {
        std::printf("[PASS] %s (grouped + interleaved multi-seq layer_inp & paired drafts match)\n", label);
    }
    return ok;
}

bool test_warmup_and_gf_cache_moe_parity(const char * label, llama_model * tgt_model, int32_t ngl) {
    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 256;
        cp.n_batch   = 64;
        cp.n_ubatch  = 64;
        cp.n_seq_max = 1;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = ngl > 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        return std::unique_ptr<llama_context, decltype(&llama_free)>(
                llama_init_from_model(tgt_model, cp), llama_free);
    };

    auto decode_tokens = [](llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0) -> bool {
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            common_batch_add(b, toks[i], pos0 + (llama_pos) i, { 0 }, i + 1 == toks.size());
        }
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc == 0;
    };

    const std::vector<llama_token> prompt = { 1, 2, 3, 4, 5, 6 };

    // Reference context: never ran warmup.
    auto ctx_ref = make_ctx();
    if (!ctx_ref || !decode_tokens(ctx_ref.get(), prompt, 0) || !decode_tokens(ctx_ref.get(), { 7 }, (llama_pos) prompt.size())) {
        std::fprintf(stderr, "[%s] reference decode failed\n", label);
        return false;
    }
    const float * ref_logits_ptr = llama_get_logits_ith(ctx_ref.get(), 0);
    if (!ref_logits_ptr) {
        std::fprintf(stderr, "[%s] missing reference logits\n", label);
        return false;
    }
    std::vector<float> ref_logits(ref_logits_ptr, ref_logits_ptr + kVocab);

    // Warmup context: run 1-token warmup (routes all experts), clear memory, disable warmup,
    // decode the multi-token prompt (which would detach the 1-token warmup graph into gf_cache
    // if warmup weren't excluded/cleared), then decode the 1-token step and verify exact parity.
    auto ctx_warm = make_ctx();
    if (!ctx_warm) {
        std::fprintf(stderr, "[%s] warmup context init failed\n", label);
        return false;
    }
    llama_set_warmup(ctx_warm.get(), true);
    if (!decode_tokens(ctx_warm.get(), { kEosToken }, 0)) {
        std::fprintf(stderr, "[%s] warmup decode failed\n", label);
        return false;
    }
    llama_memory_clear(llama_get_memory(ctx_warm.get()), true);
    llama_synchronize(ctx_warm.get());
    llama_set_warmup(ctx_warm.get(), false);

    if (!decode_tokens(ctx_warm.get(), prompt, 0) || !decode_tokens(ctx_warm.get(), { 7 }, (llama_pos) prompt.size())) {
        std::fprintf(stderr, "[%s] post-warmup decode failed\n", label);
        return false;
    }
    const float * warm_logits = llama_get_logits_ith(ctx_warm.get(), 0);
    if (!warm_logits) {
        std::fprintf(stderr, "[%s] missing post-warmup logits\n", label);
        return false;
    }
    float max_diff = 0.0f;
    for (int32_t i = 0; i < kVocab; ++i) {
        max_diff = std::max(max_diff, std::fabs(ref_logits[i] - warm_logits[i]));
    }
    if (!(max_diff < 1e-4f)) {
        std::fprintf(stderr, "[%s] post-warmup 1-token decode diverged from reference (max_diff=%g)\n", label, max_diff);
        return false;
    }

    // Exercise multi-shape gf_cache alternating decode (n=1, 3, 2, 1) and compare to reference.
    const std::vector<llama_token> step_a = { 8, 9, 10 };
    const std::vector<llama_token> step_b = { 11, 12 };
    const std::vector<llama_token> step_c = { 13 };
    llama_pos pos = (llama_pos) prompt.size() + 1;
    if (!decode_tokens(ctx_ref.get(), step_a, pos) || !decode_tokens(ctx_warm.get(), step_a, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_a failed\n", label);
        return false;
    }
    pos += (llama_pos) step_a.size();
    if (!decode_tokens(ctx_ref.get(), step_b, pos) || !decode_tokens(ctx_warm.get(), step_b, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_b failed\n", label);
        return false;
    }
    pos += (llama_pos) step_b.size();
    if (!decode_tokens(ctx_ref.get(), step_c, pos) || !decode_tokens(ctx_warm.get(), step_c, pos)) {
        std::fprintf(stderr, "[%s] multi-shape step_c failed\n", label);
        return false;
    }
    const float * ref_final  = llama_get_logits_ith(ctx_ref.get(), 0);
    const float * warm_final = llama_get_logits_ith(ctx_warm.get(), 0);
    float final_diff = 0.0f;
    for (int32_t i = 0; i < kVocab; ++i) {
        final_diff = std::max(final_diff, std::fabs(ref_final[i] - warm_final[i]));
    }
    if (!(final_diff < 1e-4f)) {
        std::fprintf(stderr, "[%s] multi-shape gf_cache decode diverged (max_diff=%g)\n", label, final_diff);
        return false;
    }
    std::fprintf(stderr, "[%s] OK (warmup_diff=%g, gf_cache_diff=%g)\n", label, max_diff, final_diff);
    return true;
}

} // namespace

int main() {
    llama_backend_init();

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "chelaserver-test-qwen4-dspark";
    std::filesystem::create_directories(tmp);
    const auto tgt_path          = tmp / "qwen4exp.gguf";
    const auto dspark_conf_path  = tmp / "dspark-conf.gguf";
    const auto dspark_d2t_path   = tmp / "dspark-d2t-rnn.gguf";
    const auto dflash2_path      = tmp / "dflash2.gguf";

    drafter_spec dspark_conf;
    dspark_conf.dspark             = true;
    dspark_conf.sample_from_anchor = true;
    dspark_conf.has_confidence     = true;
    dspark_conf.conf_bias          = 0.0f; // sigmoid(0) = 0.5 -> pruned at 0.9999, kept at 0.01
    dspark_conf.target_layers      = { 1, 2, 4 };

    drafter_spec dspark_d2t;
    dspark_d2t.dspark             = true;
    dspark_d2t.sample_from_anchor = false;
    dspark_d2t.has_confidence     = false;
    dspark_d2t.with_d2t           = true;
    dspark_d2t.with_joint_rnn     = true;
    dspark_d2t.per_layer_ctx_mix  = true;
    dspark_d2t.target_layers      = { 1, 3, 4 };

    drafter_spec dflash2;
    dflash2.dflash2       = true;
    dflash2.target_layers = { 1, 3, 4 };
    dflash2.vocab_pre     = "qwen35"; // mirrors real DFlash2 GGUF compatibility with Qwen4 target

    bool ok = write_qwen4exp_gguf(tgt_path)
           && write_drafter_gguf(dspark_conf_path, dspark_conf)
           && write_drafter_gguf(dspark_d2t_path, dspark_d2t)
           && write_drafter_gguf(dflash2_path, dflash2);

    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    const int n_gen = 12;

    std::vector<int32_t> gpu_modes = { 0 };
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr) {
        gpu_modes.push_back(99);
    }

    for (int32_t ngl : gpu_modes) {
        if (!ok) {
            break;
        }
        const std::string tag = ngl > 0 ? "gpu" : "cpu";
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = ngl;
        llama_model * tgt_model = llama_model_load_from_file(tgt_path.string().c_str(), mparams);
        if (!tgt_model) {
            std::fprintf(stderr, "failed to load synthetic qwen4exp (%s)\n", tag.c_str());
            ok = false;
            break;
        }

        llama_tokens expected;
        if (!greedy_reference(tgt_model, prompt, n_gen, expected)) {
            std::fprintf(stderr, "greedy_reference failed (%s)\n", tag.c_str());
            llama_model_free(tgt_model);
            ok = false;
            break;
        }

        ok = ok && run_speculative_case(
                ("dspark-anchor-conf-" + tag).c_str(),
                tgt_model, dspark_conf_path, ngl, prompt, expected,
                /*check_d2t_even=*/false, /*check_conf_pruning=*/true,
                /*check_reject_explicit_pmin=*/false, /*expected_draft_len=*/4);

        ok = ok && run_speculative_case(
                ("dspark-d2t-rnn-ctxmix-" + tag).c_str(),
                tgt_model, dspark_d2t_path, ngl, prompt, expected,
                /*check_d2t_even=*/true, /*check_conf_pruning=*/false,
                /*check_reject_explicit_pmin=*/true, /*expected_draft_len=*/3);

        ok = ok && run_speculative_case(
                ("dflash2-conv-selector-" + tag).c_str(),
                tgt_model, dflash2_path, ngl, prompt, expected,
                /*check_d2t_even=*/false, /*check_conf_pruning=*/false,
                /*check_reject_explicit_pmin=*/false, /*expected_draft_len=*/3);

        ok = ok && test_ngram_and_paired_dispatch(
                ("ngram-paired-dispatch-" + tag).c_str(),
                tgt_model, dflash2_path, ngl);

        ok = ok && test_draft_device_selection(
                ("draft-device-check-" + tag).c_str(),
                tgt_model, dflash2_path);

        ok = ok && test_multiseq_layer_inp_order(
                ("multiseq-layer-inp-order-" + tag).c_str(),
                tgt_model, dflash2_path, ngl);

        ok = ok && test_warmup_and_gf_cache_moe_parity(
                ("warmup-gf-cache-moe-parity-" + tag).c_str(),
                tgt_model, ngl);

        llama_model_free(tgt_model);

#ifdef INFERSD_TEST_WITH_SERVER
        ok = ok && test_server_slot_ngram_paired_adapt(
                ("server-slot-ngram-paired-adapt-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);

        ok = ok && test_server_completion_dflash2_p_min(
                ("server-completion-dflash2-pmin-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);

        ok = ok && test_server_paired_decode_probe(
                ("server-paired-decode-probe-" + tag).c_str(),
                tgt_path, dflash2_path, ngl);
#endif
    }

#ifdef INFERSD_TEST_WITH_SERVER
    ok = ok && test_server_slot_draft_ngl("server-slot-draft-ngl", tgt_path, dflash2_path);
#endif

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    llama_backend_free();
    return ok ? 0 : 1;
}
