# SPDX-License-Identifier: Apache-2.0
"""The models Chela Server supports, with the facts of their tested quantization.

Each model's facts are ``model_facts_json`` of the engine's facts of its shards
(``chelaserver --ssd-model-facts``) at the revision named, so a speed
estimate needs no download. ``lookup_bytes`` counts
the dense tensors a token reads one row of rather than whole: the token
embeddings, DeepSeek-V4.1's engram tables and the per-layer embeddings in Qwen and Gemma
(Gemma's token embeddings are also its output projection, read whole).
"""

from __future__ import annotations

from dataclasses import dataclass

from chelaserver.strategy.inputs import ModelFacts, model_facts_from


@dataclass(frozen=True)
class Model:
    repo: str
    quantization: str
    revision: str  # the Hugging Face commit the facts were read at
    facts: ModelFacts
    lookup_bytes: int
    # the MTP draft head file in the repository that the launch drafts with, "" for none: its
    # routed experts read little more than the tested quantization's (a cache slot holds the
    # largest expert)
    head: str = ""

    @property
    def dense_read_bytes(self) -> int:
        """The dense weights one token reads whole."""
        return self.facts.dense_bytes - self.lookup_bytes


def _shards(prefix: str, count: int) -> list[str]:
    return [f"{prefix}-{index:05d}-of-{count:05d}.gguf" for index in range(1, count + 1)]


MODELS: tuple[Model, ...] = (
    Model(
        "mrfakename/DeepSeek-V4.1-Flash-1017-GGUF",
        "Q8_0",
        "1df54e7d1b1e442051ad393ce871870a929f243e",
        model_facts_from(
            {
                "paths": _shards("Q8_0/DeepSeek-V4.1-Flash-1017-Q8_0", 10),
                "architecture": "deepseek41",
                "dense_bytes": 219170559968,
                "layer_format_bytes": [
                    ["Q8_0", 216166225440],
                    ["BF16", 197296128],
                    ["F32", 159363520],
                ],
                "experts": {
                    "layers": 40,
                    "count": 384,
                    "used": 6,
                    "roles": {
                        "gate": {"formats": [["MXFP4", 40, 6266880]], "rows": 2304, "cols": 5120},
                        "up": {"formats": [["MXFP4", 40, 6266880]], "rows": 2304, "cols": 5120},
                        "down": {"formats": [["MXFP4", 40, 6266880]], "rows": 5120, "cols": 2304},
                    },
                    "expert_bytes": 18800640,
                    "expert_read_bytes": 18812928,
                    "format_bytes": [["MXFP4", 288777830400]],
                },
            }
        ),
        210226042400,
    ),
    Model(
        "unsloth/Muse-Spark-Open-816B-A42B-GGUF",
        "UD-Q4_K_XL",
        "c00670568b6ce5e56a247f67091247984df2a01e",
        model_facts_from(
            {
                "paths": _shards("UD-Q4_K_XL/Muse-Spark-Open-816B-A42B-UD-Q4_K_XL", 12),
                "architecture": "muse-spark",
                "dense_bytes": 22842110976,
                "layer_format_bytes": [["Q8_0", 18788384768], ["F32", 536441856]],
                "experts": {
                    "layers": 62,
                    "count": 256,
                    "used": 8,
                    "roles": {
                        "gate": {"formats": [["Q4_K", 62, 9437184]], "rows": 4096, "cols": 4096},
                        "up": {"formats": [["Q4_K", 62, 9437184]], "rows": 4096, "cols": 4096},
                        "down": {"formats": [["Q5_K", 62, 11534336]], "rows": 4096, "cols": 4096},
                    },
                    "expert_bytes": 30408704,
                    "expert_read_bytes": 30420992,
                    "format_bytes": [["Q4_K", 299573968896], ["Q5_K", 183072980992]],
                },
            }
        ),
        1758625792,
    ),
    Model(
        "unsloth/Qwen3.6-35B-A3B-GGUF",
        "UD-Q4_K_XL",
        "a483e9e6cbd595906af30beda3187c2663a1118c",
        model_facts_from(
            {
                "paths": ["Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"],
                "architecture": "qwen35moe",
                "dense_bytes": 2678180352,
                "layer_format_bytes": [["Q8_0", 1492910080], ["F32", 104573440]],
                "experts": {
                    "layers": 40,
                    "count": 256,
                    "used": 8,
                    "roles": {
                        "gate": {
                            "formats": [["Q4_K", 39, 589824], ["Q5_K", 1, 720896]],
                            "rows": 512,
                            "cols": 2048,
                        },
                        "up": {
                            "formats": [["Q4_K", 39, 589824], ["Q5_K", 1, 720896]],
                            "rows": 512,
                            "cols": 2048,
                        },
                        "down": {
                            "formats": [["Q5_K", 36, 720896], ["Q6_K", 4, 860160]],
                            "rows": 2048,
                            "cols": 512,
                        },
                    },
                    "expert_bytes": 2301952,
                    "expert_read_bytes": 2314240,
                    "format_bytes": [
                        ["Q4_K", 11777605632],
                        ["Q5_K", 7012876288],
                        ["Q6_K", 880803840],
                    ],
                },
            }
        ),
        540344320,
    ),
    Model(
        "bartowski/Qwen3.8-Flash-Next-GGUF",
        "IQ4_XS",
        "db3a185731e162be9ffa4d52d20d7509939e60e8",
        model_facts_from(
            {
                "paths": _shards("Qwen3.8-Flash-Next-IQ4_XS/Qwen3.8-Flash-Next-IQ4_XS", 3),
                "architecture": "qwen4exp",
                "dense_bytes": 32239669760,
                "layer_format_bytes": [
                    ["IQ4_XS", 1279139840],
                    ["Q8_0", 459571200],
                    ["F32", 297561600],
                    ["IQ4_NL", 199065600],
                    ["Q6_K", 154828800],
                    ["Q5_K", 129761280],
                    ["BF16", 47185920],
                    ["F16", 81920],
                ],
                "experts": {
                    "layers": 48,
                    "count": 512,
                    "used": 10,
                    "roles": {
                        "gate": {"formats": [["IQ4_XS", 48, 870400]], "rows": 640, "cols": 2560},
                        "up": {"formats": [["IQ4_XS", 48, 870400]], "rows": 640, "cols": 2560},
                        "down": {"formats": [["IQ4_NL", 48, 921600]], "rows": 2560, "cols": 640},
                    },
                    "expert_bytes": 2662400,
                    "expert_read_bytes": 2678784,
                    "format_bytes": [["IQ4_XS", 42781900800], ["IQ4_NL", 22649241600]],
                },
            }
        ),
        29137853440,
        # Q4_0 experts: down as large as IQ4_NL's, gate and up 6 % larger than IQ4_XS's
        head="mtp-Qwen3.8-Flash-Next-Q4_0.gguf",
    ),
    Model(
        "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "Q4_0",
        "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
        model_facts_from(
            {
                "paths": ["gemma-4-E4B_q4_0-it.gguf"],
                "architecture": "gemma4",
                "dense_bytes": 5139117224,
                "layer_format_bytes": [["Q4_0", 2219212800], ["F32", 2229416]],
                "experts": None,
            }
        ),
        2312110080,  # per_layer_token_embd.weight
    ),
    Model(
        "unsloth/Qwen4-35B-A3B-GGUF",
        "UD-Q4_K_M",
        "85a51187d937d87d799be9a10fa30732ee31432c",
        model_facts_from(
            {
                "paths": _shards("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M", 2),
                "architecture": "qwen4exp",
                "dense_bytes": 14430257664,
                "embedded_draft_layers": 1,
                "layer_format_bytes": [
                    ["Q8_0", 1856389120],
                    ["F32", 90919424],
                    ["BF16", 68157440],
                    ["F16", 65536],
                ],
                "cuda_layer_bytes": [50419200, 92526080, 50419200, 46087936]
                + [50419200, 50419200, 50419200, 46087936] * 9
                + [544833920],
                "experts": {
                    "layers": 40,
                    "count": 256,
                    "used": 8,
                    "roles": {
                        "gate": {
                            "formats": [
                                ["Q4_K", 24, 589824],
                                ["IQ4_XS", 8, 557056],
                                ["Q5_K", 8, 720896],
                            ],
                            "rows": 512,
                            "cols": 2048,
                        },
                        "up": {
                            "formats": [
                                ["Q4_K", 24, 589824],
                                ["IQ4_XS", 8, 557056],
                                ["Q5_K", 8, 720896],
                            ],
                            "rows": 512,
                            "cols": 2048,
                        },
                        "down": {
                            "formats": [["Q5_K", 32, 720896], ["Q6_K", 8, 860160]],
                            "rows": 2048,
                            "cols": 512,
                        },
                    },
                    "expert_bytes": 2301952,
                    "expert_read_bytes": 2314240,
                    "format_bytes": [
                        ["Q5_K", 8858370048],
                        ["Q4_K", 7247757312],
                        ["IQ4_XS", 2281701376],
                        ["Q6_K", 1761607680],
                    ],
                },
            }
        ),
        11869892608,  # token_embd.weight and per_layer_token_embd.weight
    ),
)
