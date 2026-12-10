<!-- SPDX-License-Identifier: Apache-2.0 -->
# Supported models

## Choosing a model

| Chela Server entry point | Supported models |
| --- | --- |
| Download with `chela-server cli -hf` or `chela-server serve -hf` | Catalogued models in the [download catalog](../framework/src/chelaserver/app/catalog.py) (DeepSeek-V4.1-Flash-1017, Muse-Spark-Open, Qwen3.6-35B-A3B, Qwen3.8 Flash Next, Qwen4-35B-A3B and Gemma 4 E4B) default to their tested unique quantization. Other Hugging Face repositories are also accepted via `-hf` / `--hf-repo owner/name[:quantization]`, or an exact path via `-hff` / `--hf-file`. |
| Stream routed MoE experts from SSD | DeepSeek-V4.1 (`deepseek41`), HY-V4 (`hy_v4`, with optional fused pre-SiLU SwiGLU clamp), Muse Spark (`muse-spark`), Kimi K3 and K3.1 text (`kimi-k3`, `kimi-k31`), ungated `relu_sqr` MoE architectures (`ergo`, `nemotron_h_moe`), and standard SiLU-gated MoE GGUF architectures: `afmoe`, `arctic`, `bailingmoe`, `bailingmoe2`, `cohere2moe`, `dbrx`, `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek32`, `dots1`, `ernie4_5-moe`, `exaone-moe`, `glm4moe`, `glm-dsa`, `granite`, `granitehybrid`, `granitemoe`, `hunyuan-moe`, `hy_v3`, `jamba`, `kimi-linear`, `lfm2moe`, `llada-moe`, `llama`, `mimo2`, `minicpm`, `minicpm5_moe`, `minimax-m2`, `mistral3`, `mistral4`, `mistral-large4`, `olmoe`, `phimoe`, `qwen2moe`, `qwen35moe`, `qwen3moe`, `qwen3next`, `qwen3vlmoe`, `qwen4exp`, and `rnd1`. This path accepts unscaled routed expert weight tensors without expert biases — either separate `up`, `down` (and `gate` for gated models) or contiguous split-half merged `gate_up` plus `down` for gated models — in a layout and quantization the executor accepts. [SSD expert adapters](../engine/src/ssd/model-adapter.cpp) |
| Open a local GGUF with `chela-server cli -m` or `chela-server serve -m` | For a split GGUF, pass the first shard. A dense decoder can run without a model profile. When the launcher detects supported separate or merged `gate_up` routed expert weights, it uses the SSD expert path and requires a supported profile and adapter. For example, `chelaserver -m` can run a `qwen3moe` model directly using its native graph and in-memory experts. [Launcher rules](../framework/src/chelaserver/launch/typed.py) |

## Native GGUF model families

Look up the GGUF header's `general.architecture` in the table. These IDs have a parameter loader, tensor loader and model graph in Chela Server. Support applies to the tensor layout, quantization and task implemented by that graph. For example, a BERT embedding model uses the encoder path and a LLaDA model uses the diffusion path. [Chela Server GGUF names](../engine/src/llama-arch.cpp) · [Native model dispatch](../engine/src/llama-model.cpp)

The comparison uses Chela Server [`c4dcdb2`](https://github.com/wici-ai/inferssd/tree/c4dcdb24f7bd930cee605977f360632d98f5b11b) and llama.cpp [`08dc1ce`](https://github.com/ggml-org/llama.cpp/blob/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/src/llama-model.cpp#L44-L415). The upstream [model-family list](https://github.com/ggml-org/llama.cpp/blob/f42e29fdf199481effd31f281bf095ec6067757b/README.md#text-only) gives familiar checkpoint names. Llama 3 and Mistral 7B, for example, both use `llama`.

| Model family | Supported GGUF architecture IDs |
| --- | --- |
| Llama 1–4, Mistral 7B, Mixtral, Mistral 3/4. Llama and Mistral derivatives include Chinese LLaMA/Alpaca, Koala, Vigogne, GritLM 7B/8x7B and Bielik 11B v2.3. | `llama`, `llama4`, `mistral3`, `mistral4` |
| Qwen, Qwen2/2.5, Qwen3, Qwen3-Next, Qwen3.5 and later Qwen variants using these IDs | `qwen`, `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`, `qwen3moe`, `qwen3next`, `qwen3vl`, `qwen3vlmoe`, `qwen35`, `qwen35moe`, `qwen4exp` |
| Amazon Ergo | `ergo` |
| DeepSeek, GigaChat-20B-A3B, DeepSeek-V2/V3 and R1 GGUFs using the V2 graph, DeepSeek-OCR, DeepSeek-V4.1 | `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek41` |
| Gemma 1–4, Gemma 3n | `gemma`, `gemma2`, `gemma3`, `gemma3n`, `gemma4` |
| Kimi Linear, Kimi K3 (text), Muse Spark, MiniMax M2, MiMo, Step | `kimi-linear`, `kimi-k3`, `muse-spark`, `minimax-m2`, `mimo2`, `step35` |
| ChatGLM, GLM-4, GLM with DSA, Hunyuan, Baichuan, InternLM2 | `chatglm`, `glm4`, `glm4moe`, `glm-dsa`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`, `baichuan`, `internlm2` |
| Bailing (Ling/Ring), ERNIE, EXAONE, MiniCPM, PLaMo | `bailingmoe`, `bailingmoe2`, `ernie4_5`, `ernie4_5-moe`, `exaone`, `exaone4`, `exaone-moe`, `minicpm`, `minicpm3`, `plamo`, `plamo2`, `plamo3` |
| GPT-2, GPT-NeoX/Pythia, gpt-oss, Falcon, BLOOM (including Poro 34B), MPT, Phi | `gpt2`, `gptneox`, `gpt-oss`, `falcon`, `falcon-h1`, `bloom`, `mpt`, `phi2`, `phi3`, `phimoe` |
| Command R, Cohere, Granite, Nemotron, OLMo | `command-r`, `cohere2`, `granite`, `granitemoe`, `granitehybrid`, `nemotron`, `nemotron_h`, `nemotron_h_moe`, `olmo`, `olmo2`, `olmoe` |
| Mamba, Jamba, LFM2, RWKV | `mamba`, `mamba2`, `jamba`, `lfm2`, `lfm2moe`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `arwkv7` |
| StarCoder, CodeShell, MainCoder, Refact, StableLM, SmolLM3, OpenELM | `starcoder`, `starcoder2`, `codeshell`, `maincoder`, `refact`, `stablelm`, `smollm3`, `openelm` |
| DBRX, Grok, Arctic, AFMoE, GroveMoE, dots, SmallThinker | `dbrx`, `grok`, `arctic`, `afmoe`, `grovemoe`, `dots1`, `smallthinker` |
| Apertus, Arcee, BitNet, Deci, Jais, Orion, Pangu Embedded, PLM, Seed-OSS, Xverse | `apertus`, `arcee`, `bitnet`, `deci`, `jais`, `jais2`, `orion`, `pangu-embedded`, `plm`, `seed_oss`, `xverse` |
| BERT and related encoders, Llama Embed, Gemma Embedding | `bert`, `modern-bert`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`, `llama-embed`, `gemma-embedding` |
| T5/Flan-T5 and T5 encoder | `t5`, `t5encoder` |
| Dream, LLaDA, RND1 (diffusion) | `dream`, `llada`, `llada-moe`, `rnd1` |
| CogVLM, PaddleOCR, Chameleon (text output), WavTokenizer (audio decoder) | `cogvlm`, `paddleocr`, `chameleon`, `wavtokenizer-dec` |

## Multimodal models

The native server accepts a matching projector GGUF with `--mmproj`. Supported image-input families include LLaVA 1.5/1.6, MiniCPM-V, Pixtral, InternVL 2.5/3, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen4-35B-A3B (F16 projector), LFM2-VL and the vision-capable Gemma 3/4 variants. Supported audio-input families include Ultravox 0.5, Voxtral Mini, Qwen2-Audio, Qwen3-ASR and Gemma 4 E2B/E4B. Qwen2.5-Omni supports image and audio input. [Chela Server projector dispatch](../engine/tools/mtmd/clip.cpp) · [llama.cpp multimodal model list](https://github.com/ggml-org/llama.cpp/blob/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/docs/multimodal.md#pre-quantized-models)
