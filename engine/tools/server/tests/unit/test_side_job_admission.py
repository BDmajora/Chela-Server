# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
import os
import re
import time

import pytest
import requests

from utils import ServerProcess

MARKED = {"X-WiCi-Side-Job": "non-evicting"}


@pytest.fixture
def server(tmp_path):
    # This projector produces 64 image embeddings, decoded in four batches below.
    server = ServerProcess()
    server.model_hf_repo = "ggml-org/SmolVLM-256M-Instruct-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_alias = "local"
    server.n_ctx = 256
    server.n_slots = 2
    server.n_batch = server.n_ubatch = 16
    server.n_threads = 2
    server.kv_unified = server.server_slots = server.jinja = True
    server.chat_template = "chatml"
    server.cache_ram = 0
    server.log_path = str(tmp_path / "server.log")
    server.extra_args = ("--ignore-eos", "--n-gpu-layers", "0", "--no-mmproj-offload")
    return server


def message(content, **kwargs):
    return {"model": "local", "max_tokens": 2, "messages": [{"role": "user", "content": content}], **kwargs}


def image_prompt():
    # One-pixel PNG keeps the input local and selects a single 64-token image chunk.
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data":
             "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jwZkAAAAASUVORK5CYII="}}
    return [image, {"type": "text", "text": "Name the color."}]


@contextmanager
def generating(server, content, headers=None):
    url = f"http://{server.server_host}:{server.server_port}/v1/messages"
    with requests.post(url, json=message(content, stream=True, max_tokens=1024),
                       headers=headers, stream=True, timeout=60) as response:
        response.raise_for_status()
        lines = response.iter_lines(chunk_size=1)
        for line in lines:
            if line == b"event: content_block_delta":
                yield lines
                return
        pytest.fail("stream ended before the first output token")


@pytest.mark.parametrize("content", [" blue" * 145, image_prompt()], ids=["text", "image"])
def test_marked_prefill_rejection_keeps_http_status(server, content):
    server.start()
    foreground = message(" red" * 193)
    result = server.make_request("POST", "/v1/messages", data=foreground)
    assert result.status_code == 200
    for stream in (False, True):
        result = server.make_request("POST", "/v1/messages", headers=MARKED,
                                     data=message(content, stream=stream))
        assert result.status_code == 503
        assert "No free KV space" in result.body["error"]["message"]
    replay = server.make_request("POST", "/v1/messages", data=foreground)
    assert replay.status_code == 200
    assert replay.body["usage"]["cache_read_input_tokens"] >= 193


@pytest.mark.skipif(os.name == "nt", reason="TerminateProcess bypasses the graceful shutdown handler")
def test_shutdown_only_saves_foreground(server, tmp_path):
    server.n_ctx = 4096
    server.n_slots = 3
    cache = tmp_path / "cache"
    server.extra_args += ("--cache-disk", str(cache), "--no-cache-idle-slots")
    server.start()
    # One reusable foreground slot remains idle while the other two are generating.
    warm = server.make_request("POST", "/completion", data={"prompt": " red" * 80, "n_predict": 1, "id_slot": 2})
    assert warm.status_code == 200
    with generating(server, " blue" * 140, MARKED):
        slots = server.make_request("GET", "/slots").body
        marked_slot, = [slot["id"] for slot in slots if slot["is_processing"]]
        with generating(server, " green" * 140):
            slots = server.make_request("GET", "/slots").body
            assert sum(slot["is_processing"] for slot in slots) == 2
            server.process.terminate()
            # HTTP shutdown joins the open streams after keep_states has finished.
            deadline = time.monotonic() + 15
            while "cleaning up before exit" not in (tmp_path / "server.log").read_text():
                assert time.monotonic() < deadline, "server did not finish saving slots"
                time.sleep(0.02)
    assert server.process.wait(timeout=15) == 0
    log = (tmp_path / "server.log").read_text()
    saved = re.findall(r"keep_states: id\s+(\d+).*keeping the slot", log)
    assert "2" in saved and str(marked_slot) not in saved
    assert list(cache.rglob("*.prompt"))


def test_foreground_image_retries_only_the_failed_batch(server, tmp_path):
    server.start()
    with generating(server, " blue" * 185, MARKED) as background:
        result = server.make_request("POST", "/v1/messages",
                                     data=message(image_prompt(), temperature=0))
        assert result.status_code == 200
        assert result.body["usage"]["output_tokens"] > 0
        assert b"No free KV space" in b"".join(background)
    log = (tmp_path / "server.log").read_text()
    assert re.findall(r"retrying image batch (\d+)/4 after reclaiming", log) in (["2"], ["3"], ["4"])
    assert re.findall(r"image decoded \(batch (\d+)/4\)", log) == ["1", "2", "3", "4"]
