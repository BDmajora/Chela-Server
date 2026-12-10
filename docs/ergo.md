<!-- SPDX-License-Identifier: Apache-2.0 -->
# Amazon Ergo

Chela Server's bundled engine reads `ergo` GGUF text weights and supports ungated `relu_sqr` routed experts (with per-expert post-MLP RMS normalization) in the grouped SSD expert executor. The architecture and converter definitions are backported from [llama.cpp PR #33485](https://github.com/ggml-org/llama.cpp/pull/33485) (revision `c2f3eee984da93dd421d02f392d3fe8f987e48c7`).

Native conversion emits the GGUF tensor names from merged upstream commit `9b4a75c47316f83f3d14ab8ac1189d9f459b7c26`. The loader also accepts the earlier `blk.%d.ffn_post_norm_shexp` shared-expert normalization tensor name used by pre-merge conversions.

> Note: Managed launcher support for automatic file-backed streaming of arbitrary oversized non-expert weights is tracked separately in follow-up work. With this change, run `ergo` GGUFs directly when non-expert weights fit in memory (with ungated routed experts handled either in memory or via the grouped SSD expert executor).

## Prepare the converter

Amazon publishes the original checkpoint as 65 Hugging Face safetensors shards with MXFP4 routed experts and BF16 weights (~626 GB of source tensor data; plan for ~1.25 TB if source shards and converted GGUFs share one disk). [Amazon Ergo checkpoint](https://huggingface.co/Amazon-FMR/Ergo)

From the Chela Server checkout, install the converter dependencies in a Python virtual environment:

```sh
python -m pip install -r engine/requirements/requirements-convert_hf_to_gguf.txt
```

With default lazy loading, `engine/convert_hf_to_gguf.py` streams large local tensors in bounded slices so conversion memory stays constrained when writing multi-shard outputs. It preserves MXFP4 routed experts, emits BF16 for eligible matrices with `--outtype bf16`, and keeps F32 where required. Pass `--dry-run` to inspect the planned shard sizes before writing. If conversion is interrupted, restart in an empty output directory and keep only the completed shard set.

```sh
mkdir -p /ssd/Ergo-GGUF
python engine/convert_hf_to_gguf.py /path/to/Ergo --outtype bf16 --split-max-size 16G \
  --outfile /ssd/Ergo-GGUF/Ergo.gguf --torch-threads 2
```

## Validate conversion locally

A small synthetic fixture exercises four layers with local and global attention, a dense leading block, shared experts, and MXFP4 routed experts across multiple safetensors shards:

```sh
python tests/integration/fixtures/make-ergo-fixture.py ergo-hf-fixture --shards 3
python engine/convert_hf_to_gguf.py ergo-hf-fixture --outtype bf16 --outfile ergo-fixture.gguf
python -m pytest tests/integration/test-ergo-conversion.py
```
