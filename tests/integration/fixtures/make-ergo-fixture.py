# SPDX-License-Identifier: Apache-2.0
"""Generate a portable synthetic Hugging Face Ergo MXFP4 checkpoint."""

import argparse
import json
from pathlib import Path

import sentencepiece as spm
import torch
from safetensors.torch import save_file


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def make_fixture(output, shards=1):
    output.mkdir(parents=True, exist_ok=True)
    hidden, groups, heads, experts, ffn, shared, dense = 256, 2, 4, 8, 256, 256, 384
    head = hidden // heads
    text = (
        "The capital of France is Paris. Learn why the forest, river, and stars matter. "
        "Here is a demonstration of tokenizer vocabulary. Once upon a time, a small explorer found a door. "
        "A quiet story can be repeated and each token can be compared across platforms."
    )
    corpus = output / "sample.txt"
    corpus.write_text("".join(f"{i}. {text}\n" for i in range(200)), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(output / "tokenizer"),
        model_type="unigram",
        # Like Ergo's tokenizer, the fixture must encode arbitrary input
        # bytes, including the newlines introduced by chat templates.
        vocab_size=512,
        byte_fallback=True,
        hard_vocab_limit=False,
        shuffle_input_sentence=False,
        bos_id=2,
        eos_id=1,
        pad_id=0,
        unk_id=3,
        num_threads=1,
        minloglevel=2,
    )
    vocabulary = spm.SentencePieceProcessor(
        model_file=str(output / "tokenizer.model")
    ).get_piece_size()
    save_json(
        output / "config.json",
        {
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "model_flavor": "test-fixture",
            "hidden_size": hidden,
            "head_dim": head,
            "num_attention_heads": heads,
            "num_key_value_heads": groups,
            "num_hidden_layers": 4,
            "num_dense_blocks": 1,
            "first_dense_intermediate_size": dense,
            "intermediate_size": ffn,
            "moe_intermediate_size": ffn,
            "shared_intermediate_size": shared,
            "num_experts": experts,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 256,
            "global_attention_every_n_layers": 4,
            "global_attention_scale": None,
            "local_attention_window": 32,
            "moe_expert_output_rms_norm": True,
            "moe_latent_size": 0,
            "moe_load_balance_strategy": "deepseek",
            "moe_routed_scaling_factor": 2.8284271247461903,
            "moe_routing_method": "sigmoid_topk",
            "rms_norm_eps": 1e-12,
            "rope_theta": 1000000.0,
            "source_tp_size": 1,
            "tie_word_embeddings": False,
            "torch_dtype": "bfloat16",
            "vocab_size": vocabulary,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "quantization_config": {"quant_method": "mxfp4"},
        },
    )
    save_json(
        output / "tokenizer_config.json",
        {
            "model_max_length": 256,
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "tokenizer_class": "LlamaTokenizer",
        },
    )
    rng = torch.Generator().manual_seed(56)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).mul_(0.06)

    def norm(*shape):
        return rand(*shape).add_(1.0)

    def tile(source, rows):
        # Repeat a short seeded tile to keep the archive small while keeping all weights allocated.
        return source.index_select(
            -2, torch.arange(rows) % source.shape[-2]
        ).contiguous()

    def matrix(rows, columns):
        return tile(rand(min(rows, 8), columns).bfloat16(), rows)

    def quantized(rows, columns, low, high):
        source = torch.randint(
            low, high, (experts, 8, columns), generator=rng, dtype=torch.uint8
        )
        return tile(source, rows)

    tensors = {
        "norm.weight": norm(hidden),
        "output.weight": matrix(vocabulary, hidden),
        "tok_embeddings.weight": matrix(vocabulary, hidden),
    }
    for i in range(4):
        layer = {
            "attention.k_norm.weight": norm(head),
            "attention.q_norm.weight": norm(head),
            "attention.wo.weight": matrix(hidden, hidden),
            "attention.wqkv.weight": matrix(hidden + 2 * groups * head, hidden),
            "attention_norm.weight": norm(hidden),
            "ffn_norm.weight": norm(hidden),
            "post_attention_norm.weight": norm(hidden),
            "post_attention_residual.scale": rand(hidden),
            "post_ffn_norm.weight": norm(hidden),
            "post_ffn_residual.scale": rand(hidden),
        }
        if i == 0:
            layer.update(
                {
                    "feed_forward.down.weight": matrix(hidden, dense),
                    "feed_forward.up.weight": matrix(dense, hidden),
                }
            )
        else:
            layer.update(
                {
                    "feed_forward.down_proj": quantized(hidden, ffn // 2, 0, 256),
                    "feed_forward.down_proj_scale": quantized(
                        hidden, ffn // 32, 121, 124
                    ),
                    "feed_forward.expert_output_norm.scale": norm(experts, hidden),
                    "feed_forward.gate_kernel": matrix(hidden, experts),
                    "feed_forward.router_bias": rand(experts),
                    "feed_forward.shared_down_proj": matrix(shared, hidden),
                    "feed_forward.shared_expert_output_norm.scale": norm(hidden),
                    "feed_forward.shared_up_proj": matrix(hidden, shared),
                    "feed_forward.up_proj": quantized(ffn, hidden // 2, 0, 256),
                    "feed_forward.up_proj_scale": quantized(
                        ffn, hidden // 32, 121, 124
                    ),
                }
            )
        tensors.update({f"layers.{i}.{name}": tensor for name, tensor in layer.items()})
    if not 1 <= shards <= len(tensors):
        raise ValueError(f"expected 1 to {len(tensors)} fixture shards, got {shards}")
    if shards == 1:
        save_file(tensors, output / "model.safetensors", metadata={"format": "pt"})
    else:
        weight_map = {}
        names = sorted(tensors)
        for i in range(shards):
            filename = f"model-{i + 1:05}-of-{shards:05}.safetensors"
            part = {name: tensors[name] for name in names[i::shards]}
            save_file(part, output / filename, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(part, filename))
        save_json(output / "model.safetensors.index.json", {
            "metadata": {"total_size": sum(tensor.nbytes for tensor in tensors.values())},
            "weight_map": weight_map,
        })
    print(f"{len(tensors)} synthetic Ergo tensors, {vocabulary} tokens, {shards} Safetensors files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    make_fixture(args.directory, args.shards)


if __name__ == "__main__":
    main()
