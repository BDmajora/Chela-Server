// SPDX-License-Identifier: Apache-2.0
#include "models.h"

#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <algorithm>
#include <cmath>

static ggml_tensor * dflash_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur) / n);
    res = ggml_mul_mat(ctx, rot, res);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

static ggml_tensor * build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            ggml_tensor * zeros = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, hidden->type, hidden_size, tap, n_blocks), 0.0f);
            values = ggml_concat(ctx0, zeros, previous, 1);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Apply base [hidden_size] and grouped dynamic coeff [1, n_groups, n_tokens] without materializing
        // the 16x-expanded [group_size, n_groups, kernel_size, n_tokens] weight tensor.
        ggml_tensor * base_t = ggml_view_1d(ctx0, base, hidden_size,
                side * base->nb[2] + tap * base->nb[1]);
        ggml_tensor * term_base = ggml_mul(ctx0, values, base_t);

        ggml_tensor * coeff_t = ggml_cont(ctx0, ggml_view_3d(ctx0, coeffs,
                n_groups, 1, n_tokens,
                coeffs->nb[1], coeffs->nb[3],
                side * coeffs->nb[2] + tap * coeffs->nb[1]));
        coeff_t = ggml_reshape_3d(ctx0, coeff_t, 1, n_groups, n_tokens);
        ggml_tensor * term_dyn = ggml_reshape_2d(ctx0,
                ggml_mul(ctx0, ggml_reshape_3d(ctx0, values, group_size, n_groups, n_tokens), coeff_t),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_add(ctx0, term_base, term_dyn);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
// When block_size > 1, `hidden` and `res->t_logits` hold only positions 1..block_size-1
// (anchor position 0 is never projected or scored).
static void build_dflash2_selector(
        llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden, int64_t block_size) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = hidden->ne[1];
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0 && g.n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);

    const int64_t sel_block_size   = n_tokens / n_blocks;
    const int64_t input_block_size = g.n_tokens / n_blocks;
    const int64_t row_used         = top_k + top_k * top_k;

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        GGML_ASSERT(sel_block_size == block_size - 1);

        ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
        ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
        ggml_tensor * unary       = ggml_reshape_2d(ctx0,
                ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
        ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, hidden);

        // Everything below indexes [.., sel_block_size, n_blocks] where index p corresponds
        // to block position (p + 1): the block position varies fastest, sequences are outer.
        ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, sel_block_size, n_blocks);
        ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, sel_block_size, n_blocks);
        ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  sel_block_size, n_blocks);

        // a position's score reads only the candidate sets at pos-1 and pos, so a run
        // of positions has no internal dependency and scores in one batched matmul
        auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
            ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
            ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                        unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
            ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                        gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

            const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

            ggml_tensor * successor = ggml_reshape_4d(ctx0,
                    ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                    rank, top_k, n_pos, n_blocks);
            ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                    ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                    rank, n_pred, n_pos, n_blocks);

            ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
            ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
            ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
            if (n_pred == 1) {
                score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
            }
            ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
            score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
            if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
                const float cap = hparams.f_final_logit_softcapping;
                score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
            }

            ggml_tensor * row = ggml_concat(ctx0,
                    ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                    ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
            return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
        };

        // Block position 1 (index 0 in cand_blk): predecessor is the anchor token.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, input_block_size * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(0, 1, anchor_ids), 1);

        if (block_size > 2) {
            ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                            cand_blk->nb[1], cand_blk->nb[2], 0)),
                    top_k * (block_size - 2) * n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(1, block_size - 2, prev_ids), 1);
        }
    }

    if (input_block_size > block_size) {
        packed = ggml_pad(ctx0, packed, 0, input_block_size - block_size, 0, 0);
    }
    packed = ggml_reshape_2d(ctx0, packed, n_embd, g.n_tokens);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

ggml_tensor * llm_build_dflash::draft_output_rows(ggml_tensor * hidden) {
    // During graph reservation only the trained block needs vocabulary projection.
    const int64_t blocks = ubatch.n_seqs_unq;
    GGML_ASSERT(blocks > 0 && n_tokens % blocks == 0);
    const int64_t input_block_size = n_tokens / blocks;
    const int64_t block_size       = hparams.dflash_block_size;
    if (input_block_size > block_size) {
        auto * rows = ggml_reshape_3d(ctx0, hidden, n_embd, input_block_size, blocks);
        rows = ggml_view_3d(ctx0, rows, n_embd, block_size, blocks, rows->nb[1], rows->nb[2], 0);
        return ggml_cont_2d(ctx0, rows, n_embd, block_size * blocks);
    }
    return hidden;
}

ggml_tensor * llm_build_dflash::build_dspark_input(
        const llama_model & model, ggml_tensor * tokens, ggml_tensor * embeddings) {
    const int64_t blocks = ubatch.n_seqs_unq;
    const int64_t block_size = blocks > 0 ? n_tokens / blocks : 0;
    if (block_size == 0 || n_tokens % blocks != 0 || block_size > hparams.dflash_block_size) {
        // Graph reservation can present a full ubatch outside the trained block.
        return ggml_get_rows(ctx0, embeddings, tokens);
    }

    auto * anchors = ggml_view_2d(ctx0, tokens, 1, blocks, tokens->nb[0] * block_size, 0);
    anchors = ggml_get_rows(ctx0, embeddings, ggml_cont_1d(ctx0, anchors, blocks));
    if (model.tok_norm) {
        anchors = build_norm(anchors, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    auto * input = ggml_reshape_3d(ctx0, anchors, n_embd, 1, blocks);
    if (block_size > 1) {
        auto * learned = model.dspark_mask_embd;
        learned = ggml_view_3d(ctx0, learned, n_embd, block_size - 1, 1, learned->nb[1], learned->nb[2], 0);
        learned = ggml_repeat_4d(ctx0, ggml_cast(ctx0, learned, GGML_TYPE_F32), n_embd, block_size - 1, blocks, 1);
        input = ggml_concat(ctx0, input, learned, 1);
    }
    return ggml_reshape_2d(ctx0, input, n_embd, n_tokens);
}

void llm_build_dflash::build_dspark_output(
        const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden, ggml_tensor * base,
        ggml_tensor * confidence_hidden, ggml_tensor * recurrent_input) {
    const int64_t blocks = ubatch.n_seqs_unq;
    GGML_ASSERT(blocks > 0 && base->ne[1] % blocks == 0 && n_tokens % blocks == 0);
    const int64_t block_size       = base->ne[1] / blocks;
    const int64_t input_block_size = n_tokens / blocks;
    const int64_t first            = hparams.dspark_sample_from_anchor ? 0 : 1;

    auto block_rows = [&](ggml_tensor * x, int64_t pos) {
        return ggml_view_2d(ctx0, x, x->ne[0], blocks, x->nb[1] * block_size, x->nb[1] * pos);
    };
    auto * anchors = ggml_view_2d(ctx0, tokens, 1, blocks, tokens->nb[0] * input_block_size, 0);
    auto * prev = ggml_cont_1d(ctx0, anchors, blocks);
    const auto recurrent_row = [&](int64_t width, int64_t pos, int64_t offset) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, recurrent_input, width, blocks,
                recurrent_input->nb[1] * input_block_size,
                pos * recurrent_input->nb[1] + offset * recurrent_input->nb[0]));
    };
    auto * markov_context = recurrent_input ? recurrent_row(n_embd, 0, 0) : nullptr;
    auto * inv_temp = recurrent_input && first < block_size ? recurrent_row(1, first, 1) : nullptr;
    auto * greedy = inv_temp ? ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f) : nullptr;

    ggml_tensor * packed = nullptr;
    if (first) {
        packed = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, blocks), 0.0f);
    }

    ggml_tensor * state = nullptr;
    for (int64_t pos = first; pos < block_size; ++pos) {
        auto * markov = ggml_get_rows(ctx0, model.dspark_markov_w1, prev);
        if (model.dspark_joint_proj) {
            const int64_t rank = markov->ne[0];
            if (!state) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, blocks), 0.0f);
            }
            auto * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, markov, 0),
                    ggml_cont(ctx0, block_rows(hidden, pos)), 0);
            if (markov_context) {
                joint = ggml_concat(ctx0, joint, markov_context, 0);
            }
            joint = build_lora_mm(model.dspark_joint_proj, joint);
            if (model.dspark_joint_proj_b) {
                joint = ggml_add(ctx0, joint, model.dspark_joint_proj_b);
            }
            const auto chunk = [&](int64_t step) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, blocks, joint->nb[1], step * rank * joint->nb[0]));
            };
            auto * gate = ggml_sigmoid(ctx0, chunk(0));
            auto * candidate = ggml_tanh(ctx0, chunk(1));
            state = ggml_add(ctx0, candidate, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, candidate)));
            markov = ggml_tanh(ctx0, chunk(2));
        }
        auto * bias = build_lora_mm(model.dspark_markov_w2, markov);
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }
        auto * logits = ggml_add(ctx0, block_rows(base, pos), bias);
        if (model.d2t) {
            const int64_t draft_vocab  = logits->ne[0];
            const int64_t target_vocab = model.vocab.n_tokens();
            auto * expanded = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, target_vocab, blocks), -INFINITY);
            logits = ggml_set_rows(ctx0, expanded, ggml_reshape_3d(ctx0, logits, 1, draft_vocab, blocks),
                    ggml_reshape_3d(ctx0, model.d2t, draft_vocab, 1, 1));
            logits = ggml_reshape_2d(ctx0, logits, target_vocab, blocks);
        }
        if (markov_context && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            logits = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, logits, 1.0f / cap)), cap);
        }
        cb(logits, "dspark_markov_logits", -1);
        prev = ggml_argmax(ctx0, logits);
        auto * id = ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, blocks);

        if (recurrent_input) {
            const int64_t vocab = logits->ne[0];
            const int64_t count = std::min<int64_t>(64, vocab);
            auto * ids = ggml_top_k(ctx0, logits, count);
            const auto select = [&](ggml_tensor * data, ggml_tensor * rows, int64_t width) {
                return ggml_reshape_2d(ctx0,
                        ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, data, 1, width, blocks), rows), rows->ne[0], blocks);
            };
            auto * scores = select(logits, ids, vocab);
            auto * order = ggml_argsort(ctx0, scores, GGML_SORT_ORDER_DESC);
            ids = select(ids, order, count);
            scores = select(scores, order, count);
            auto * probabilities = ggml_soft_max(ctx0, ggml_mul(ctx0, scores, inv_temp));
            auto * above = ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probabilities), recurrent_row(1, pos, 0)));
            auto * index = ggml_scale_bias(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, above), 1.0f, (float) count), -1.0f, (float) count);
            index = ggml_cast(ctx0, index, GGML_TYPE_I32);
            auto * ids_f = ggml_cast(ctx0, ids, GGML_TYPE_F32);
            auto * drawn = select(ids_f, index, count);
            auto * chosen = ggml_add(ctx0, drawn, ggml_mul(ctx0, greedy, ggml_sub(ctx0, id, drawn)));
            prev = ggml_cast(ctx0, ggml_reshape_1d(ctx0, chosen, blocks), GGML_TYPE_I32);
            auto * num = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, blocks), (float) count);
            auto * row = ggml_concat(ctx0, ggml_concat(ctx0, chosen, num, 0), ggml_concat(ctx0, ids_f, probabilities, 0), 0);
            row = ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
            packed = packed ? ggml_concat(ctx0, packed, row, 1) : row;
            continue;
        }

        ggml_tensor * confidence = nullptr;
        if (model.dspark_conf_proj) {
            auto * features = ggml_concat(ctx0,
                    ggml_cont(ctx0, block_rows(confidence_hidden ? confidence_hidden : hidden, pos)),
                    markov, 0);
            confidence = build_lora_mm(model.dspark_conf_proj, features);
            if (model.dspark_conf_proj_b) {
                confidence = ggml_add(ctx0, confidence, model.dspark_conf_proj_b);
            }
            confidence = ggml_sigmoid(ctx0, confidence);
        } else {
            confidence = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, blocks), 1.0f);
        }

        auto * row = ggml_pad(ctx0, ggml_concat(ctx0, id, confidence, 0), n_embd - 2, 0, 0, 0);
        packed = packed ? ggml_concat(ctx0, packed, row, 1) : row;
    }

    // Return the selected token and confidence for each position. Consume the full
    // model logits on the backend and keep only the selected rows for the driver.
    packed = ggml_reshape_3d(ctx0, packed, n_embd, blocks, block_size);
    packed = ggml_cont(ctx0, ggml_permute(ctx0, packed, 0, 2, 1, 3));
    if (input_block_size > block_size) {
        packed = ggml_pad(ctx0, packed, 0, input_block_size - block_size, 0, 0);
    }
    res->t_h_nextn = ggml_reshape_2d(ctx0, packed, n_embd, n_tokens);
    cb(res->t_h_nextn, "dspark_block_ids_confidence", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);
}

llm_build_dflash::llm_build_dflash(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    auto * inp_pos = build_inp_pos();
    const bool swa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;
    auto * attn     = swa ? nullptr : build_attn_inp_kv();
    auto * attn_swa = swa ? build_attn_inp_kv_iswa() : nullptr;

    auto rope = [&](ggml_tensor * cur, int il) {
        if (hparams.rope_disabled_layers[il]) {
            return cur;
        }
        if (rope_type == GGML_ROPE_TYPE_MROPE) {
            const auto & s = hparams.rope_sections;
            int sections[4] = { s[0], s[1], s[2], s[3] };
            return ggml_rope_multi(ctx0, cur, inp_pos, nullptr, n_rot, sections,
                    rope_type, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        }
        return ggml_rope_ext(ctx0, cur, inp_pos, model.layers[0].rope_freqs, n_rot,
                rope_type, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    };

    if (ubatch.embd && !ubatch.token) {
        // Fuse the target's captured inputs; only the draft's own cache is updated.
        const int64_t width = hparams.n_embd_inp_enc();
        auto features = std::make_unique<llm_graph_input_embd>(width);
        features->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        ggml_set_input(features->embd);

        const bool per_layer_mix = hparams.dflash_context_mix && !model.fc;
        auto * input = features->embd;
        const auto mix = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
            auto * mixed = ggml_reshape_2d(ctx0, build_lora_mm(weights, input), n_embd, n_tokens);
            return build_norm(mixed, norm, nullptr, LLM_NORM_RMS, il);
        };

        ggml_tensor * fused = nullptr;
        if (per_layer_mix) {
            input = ggml_reshape_3d(ctx0, input, n_embd, width / n_embd, n_tokens);
            input = ggml_cont(ctx0, ggml_permute(ctx0, input, 1, 0, 2, 3));
            if (model.dspark_markov_ctx_mix) {
                res->t_h_nextn = mix(model.dspark_markov_ctx_mix, model.dspark_markov_ctx_norm, -1);
                cb(res->t_h_nextn, "f_rnn", -1);
                ggml_build_forward_expand(gf, res->t_h_nextn);
            }
        } else {
            fused = build_norm(build_lora_mm(model.fc, input),
                    model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        }
        res->add_input(std::move(features));

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];
            const int64_t dim   = hparams.n_embd_head_k(il);
            const int64_t heads = hparams.n_head_kv(il);
            auto * cur    = per_layer_mix ? mix(layer.dflash_ctx_mix, layer.dflash_ctx_norm, il) : fused;
            auto * wk     = per_layer_mix ? layer.dflash_wk_ctx : layer.wk;
            auto * wv     = per_layer_mix ? layer.dflash_wv_ctx : layer.wv;
            auto * k_norm = per_layer_mix ? layer.dflash_attn_k_ctx_norm : layer.attn_k_norm;

            auto * K = ggml_reshape_3d(ctx0, build_lora_mm(wk, cur, per_layer_mix ? nullptr : layer.wk_s), dim, heads, n_tokens);
            auto * V = wv ? ggml_reshape_3d(ctx0, build_lora_mm(wv, cur, per_layer_mix ? nullptr : layer.wv_s), dim, heads, n_tokens)
                          : ggml_rms_norm(ctx0, K, hparams.f_norm_rms_eps);
            if (k_norm) {
                K = build_norm(K, k_norm, nullptr, LLM_NORM_RMS, il);
            }
            K = rope(K, il);

            const bool sliding = swa && hparams.is_swa(il);
            const auto * cache = attn ? attn->mctx : (sliding ? attn_swa->mctx->get_swa() : attn_swa->mctx->get_base());
            auto * rows_k = attn ? attn->get_k_idxs() : (sliding ? attn_swa->get_k_idxs_swa() : attn_swa->get_k_idxs());
            auto * rows_v = attn ? attn->get_v_idxs() : (sliding ? attn_swa->get_v_idxs_swa() : attn_swa->get_v_idxs());
            auto * rot_k  = cache->get_k_rot(il);
            auto * rot_v  = cache->get_v_rot(il);
            if (rot_k) {
                K = dflash_mul_mat_aux(ctx0, K, rot_k);
            }
            if (rot_v) {
                V = dflash_mul_mat_aux(ctx0, V, rot_v);
            }
            ggml_build_forward_expand(gf, cache->cpy_k(ctx0, K, rows_k, il));
            ggml_build_forward_expand(gf, cache->cpy_v(ctx0, V, rows_v, il));
        }
        return;
    }

    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    auto * embeddings = model.tok_embd ? model.tok_embd : target->tok_embd;
    auto * output     = model.output   ? model.output   : target->output;

    auto tokens = std::make_unique<llm_graph_input_embd>(n_embd);
    tokens->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(tokens->tokens);
    res->t_inp_tokens = tokens->tokens;

    ggml_tensor * markov_context = nullptr;
    if (hparams.dspark_f_rnn && ubatch.embd) {
        tokens->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(tokens->embd);
        markov_context = tokens->embd;
    }

    auto * x = model.dspark_mask_embd
            ? build_dspark_input(model, tokens->tokens, embeddings)
            : ggml_get_rows(ctx0, embeddings, tokens->tokens);
    res->add_input(std::move(tokens));

    if (model.tok_norm && !model.dspark_mask_embd) {
        x = build_norm(x, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    if (hparams.f_embedding_scale != 0.0f) {
        x = ggml_scale(ctx0, x, hparams.f_embedding_scale);
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t dim      = hparams.n_embd_head_k(il);
        const int64_t heads    = hparams.n_head(il);
        const int64_t kv_heads = hparams.n_head_kv(il);
        const float scale      = hparams.f_attention_scale != 0.0f
                ? hparams.f_attention_scale : 1.0f / std::sqrt(float(dim));

        auto * norm = build_norm(x, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, norm);
            norm = build_dflash2_conv(*this, norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
        }

        auto * Q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, norm, layer.wq_s), dim, heads, n_tokens);
        auto * K = ggml_reshape_3d(ctx0, build_lora_mm(layer.wk, norm, layer.wk_s), dim, kv_heads, n_tokens);
        auto * V = layer.wv
                ? ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, norm, layer.wv_s), dim, kv_heads, n_tokens)
                : ggml_rms_norm(ctx0, K, hparams.f_norm_rms_eps);
        if (layer.attn_q_norm) {
            Q = build_norm(Q, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        }
        if (layer.attn_k_norm) {
            K = build_norm(K, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        }
        Q = rope(Q, il);
        K = rope(K, il);

        auto * out = attn_swa
                ? build_attn(attn_swa, layer.wo, nullptr, layer.wo_s, Q, K, V, nullptr, layer.attn_sinks, nullptr, scale, il)
                : build_attn(attn,     layer.wo, nullptr, layer.wo_s, Q, K, V, nullptr, layer.attn_sinks, nullptr, scale, il);
        if (hparams.f_attn_out_scale != 0.0f) {
            out = ggml_scale(ctx0, out, hparams.f_attn_out_scale);
        }
        if (attn_dynamic) {
            out = build_dflash2_conv(*this, out, attn_dynamic, layer.dflash_attn_conv_base, 1);
        }
        if (layer.attn_post_norm) {
            out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        }

        auto * residual = ggml_add(ctx0, out, x);
        out = build_norm(residual, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, out);
            out = build_dflash2_conv(*this, out, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
        }
        out = build_ffn(out,
                layer.ffn_up,   nullptr, layer.ffn_up_s,
                layer.ffn_gate, nullptr, layer.ffn_gate_s,
                layer.ffn_down, nullptr, layer.ffn_down_s,
                nullptr, (llm_ffn_op_type) hparams.dflash_ffn_op, LLM_FFN_PAR, il);
        if (ffn_dynamic) {
            out = build_dflash2_conv(*this, out, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
        }
        if (layer.ffn_post_norm) {
            out = build_norm(out, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        }

        x = ggml_add(ctx0, residual, out);
        if (layer.out_scale) {
            x = ggml_mul(ctx0, x, layer.out_scale);
        }
    }

    const bool has_aux_head = model.dflash_selector_hidden || model.dspark_markov_w1;
    if (!has_aux_head) {
        if (auto * out_ids = build_inp_out_ids()) {
            x = ggml_get_rows(ctx0, x, out_ids);
        }
    }
    x = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = x;

    int64_t selector_block_size = 0;
    if (has_aux_head) {
        x = draft_output_rows(x);
        if (model.dflash_selector_hidden) {
            const int64_t blocks = ubatch.n_seqs_unq;
            selector_block_size = x->ne[1] / blocks;
            if (selector_block_size > 1) {
                // DFlash2 selector never uses anchor position 0; skip projecting it through lm_head.
                auto * rows3 = ggml_reshape_3d(ctx0, x, n_embd, selector_block_size, blocks);
                x = ggml_cont_2d(ctx0,
                        ggml_view_3d(ctx0, rows3, n_embd, selector_block_size - 1, blocks,
                                rows3->nb[1], rows3->nb[2], rows3->nb[1]),
                        n_embd, (selector_block_size - 1) * blocks);
            }
        }
    }
    auto * head_hidden = x;
    x = build_lora_mm(output, x);
    if (!model.d2t && x->ne[0] > model.vocab.n_tokens()) {
        x = ggml_cont(ctx0, ggml_view_2d(ctx0, x, model.vocab.n_tokens(), x->ne[1], x->nb[1], 0));
    }

    if (model.dflash_selector_hidden) {
        if (hparams.f_logit_scale != 0.0f) {
            x = ggml_scale(ctx0, x, hparams.f_logit_scale);
        }
        if (hparams.f_final_logit_softcapping > 0.0f && !hparams.dflash_softcap_post) {
            const float cap = hparams.f_final_logit_softcapping;
            x = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, x, 1.0f / cap)), cap);
        }
        res->t_logits = x;
        build_dflash2_selector(*this, model, res->t_inp_tokens, head_hidden, selector_block_size);
        res->t_logits = nullptr; // only the selector lattice is consumed by the draft driver
    } else if (model.dspark_markov_w1 && (!hparams.dspark_f_rnn || markov_context)) {
        cb(x, "result_output", -1);
        build_dspark_output(model, res->t_inp_tokens, head_hidden, x, nullptr, markov_context);
    } else {
        cb(x, "result_output", -1);
        res->t_logits = x;
        ggml_build_forward_expand(gf, x);
    }
}
