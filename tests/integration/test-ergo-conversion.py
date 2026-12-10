# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from pathlib import Path
import subprocess
import sys

import pytest
from sentencepiece import sentencepiece_model_pb2


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("add_prefix", [True, False])
def test_ergo_conversion_preserves_sentencepiece_prefix(tmp_path, monkeypatch, add_prefix):
    source = tmp_path / "ergo-hf"
    output = tmp_path / "ergo.gguf"
    subprocess.run(
        [sys.executable, str(REPO / "tests/integration/fixtures/make-ergo-fixture.py"),
         str(source), "--shards", "3"],
        check=True,
    )
    tokenizer = source / "tokenizer.model"
    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString(tokenizer.read_bytes())
    model.normalizer_spec.add_dummy_prefix = add_prefix
    tokenizer.write_bytes(model.SerializeToString())

    subprocess.run(
        [sys.executable, str(REPO / "engine/convert_hf_to_gguf.py"), str(source), "--outtype", "bf16",
         "--outfile", str(output), "--torch-threads", "2"],
        check=True,
    )
    monkeypatch.syspath_prepend(str(REPO / "engine/gguf-py"))
    from gguf import GGUFReader

    reader = GGUFReader(output)
    assert reader.fields["general.architecture"].contents() == "ergo"
    assert reader.fields["tokenizer.ggml.add_space_prefix"].contents() is add_prefix
    assert Counter(tensor.tensor_type.name for tensor in reader.tensors) == {
        "BF16": 18, "F32": 45, "MXFP4": 6,
    }
