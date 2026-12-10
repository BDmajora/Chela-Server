#!/usr/bin/env python3
"""A model process that dies under the router must not stay "loaded".

The router used to learn of a model process's death only when its output pipe closed. Anything the dying
process had started (ggml forks gdb to print a crash backtrace) could keep that pipe open, and the router then
called the dead model loaded for ever, answering every request with "proxy error: Could not establish
connection". Here a stand-in holds the pipe open while the model process is killed.

Runs the server named by INFERSSD_SERVER, or the first of build-linux-rocm and build-linux-cpu that starts on
this computer. Needs numpy for the tiny model it writes; no network.
"""

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"


def tiny_model(path):
    """One Llama layer with random weights and a real tokenizer: enough for the router to load and run."""
    import numpy as np
    sys.path.insert(0, str(ENGINE / "gguf-py"))
    import gguf
    reader = gguf.GGUFReader(str(ENGINE / "models" / "ggml-vocab-llama-spm.gguf"))
    out = gguf.GGUFWriter(str(path), "llama")
    n_embd, n_head, n_ff = 64, 4, 128
    out.add_name("tiny-router-test")
    out.add_context_length(512)
    out.add_embedding_length(n_embd)
    out.add_block_count(1)
    out.add_feed_forward_length(n_ff)
    out.add_head_count(n_head)
    out.add_head_count_kv(n_head)
    out.add_layer_norm_rms_eps(1e-5)
    out.add_rope_dimension_count(n_embd // n_head)
    n_vocab = 0
    for name, field in reader.fields.items():
        if not name.startswith("tokenizer."):
            continue
        value, kind = field.contents(), field.types[0]
        if kind == gguf.GGUFValueType.ARRAY:
            sub = field.types[-1]
            if sub == gguf.GGUFValueType.STRING:
                out.add_array(name, value)
            else:
                out.add_key_value(name, value, kind, sub_type=sub)
            if name == "tokenizer.ggml.tokens":
                n_vocab = len(value)
        else:
            out.add_key_value(name, value, kind)
    rng = np.random.default_rng(1)

    def weight(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    out.add_tensor("token_embd.weight", weight(n_vocab, n_embd))
    out.add_tensor("output_norm.weight", np.ones(n_embd, np.float32))
    out.add_tensor("output.weight", weight(n_vocab, n_embd))
    out.add_tensor("blk.0.attn_norm.weight", np.ones(n_embd, np.float32))
    for tensor in ("attn_q", "attn_k", "attn_v", "attn_output"):
        out.add_tensor(f"blk.0.{tensor}.weight", weight(n_embd, n_embd))
    out.add_tensor("blk.0.ffn_norm.weight", np.ones(n_embd, np.float32))
    out.add_tensor("blk.0.ffn_gate.weight", weight(n_ff, n_embd))
    out.add_tensor("blk.0.ffn_up.weight", weight(n_ff, n_embd))
    out.add_tensor("blk.0.ffn_down.weight", weight(n_embd, n_ff))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def server_binary():
    named = os.environ.get("INFERSSD_SERVER")
    candidates = [Path(named)] if named else [ROOT / "build-linux-rocm/bin/inferssd-server",
                                              ROOT / "build-linux-cpu/bin/inferssd-server"]
    for candidate in candidates:
        if candidate.is_file() and subprocess.run([str(candidate), "--version"], capture_output=True).returncode == 0:
            return candidate
    return None


class RouterCrash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = server_binary()
        if not cls.binary:
            raise unittest.SkipTest("no inferssd-server that starts here; build one or set INFERSSD_SERVER")
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("numpy is needed to write the test model")
        cls.folder = Path(tempfile.mkdtemp(prefix="router-crash-"))
        (cls.folder / "models").mkdir()
        tiny_model(cls.folder / "models" / "tiny.gguf")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def setUp(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.log = open(self.folder / "router.log", "w")
        self.router = subprocess.Popen([str(self.binary), "--host", "127.0.0.1", "--port", str(port), "--models-dir",
                                        str(self.folder / "models"), "--models-max", "1", "--models-autoload", "-c", "512",
                                        "--no-webui"], stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.holders = []
        for _ in range(200):
            try:
                self.get("/v1/models")
                break
            except OSError:
                time.sleep(0.05)

    def tearDown(self):
        for holder in self.holders:
            holder.kill()
            holder.wait()
        os.killpg(self.router.pid, signal.SIGTERM)
        try:
            self.router.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(self.router.pid, signal.SIGKILL)
            self.router.wait()
            self.fail("the router did not stop within 10 seconds")
        finally:
            self.log.close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as response:
            return json.load(response)

    def chat(self):
        body = json.dumps({"model": "tiny", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}).encode()
        request = urllib.request.Request(self.base + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            text = error.read().decode()
            try:
                return error.code, json.loads(text)
            except ValueError:
                return error.code, text

    def status(self):
        return next(m["status"] for m in self.get("/v1/models")["data"] if m["id"] == "tiny")

    def kill_model_process(self, hold_output=True):
        """Kills the loaded model's process, first giving another process its output pipe, as a forked gdb has."""
        status = self.status()
        self.assertEqual(status["value"], "loaded")
        port = status["args"][status["args"].index("--port") + 1]
        found = subprocess.run(["pgrep", "-f", "--", f"--port {port} "], capture_output=True, text=True).stdout.split()
        self.assertTrue(found, "the router calls a process loaded that does not exist")
        pid = int(found[0])
        if hold_output:
            self.holders.append(subprocess.Popen(f"exec sleep 60 > /proc/{pid}/fd/1", shell=True,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            time.sleep(0.3)
        os.kill(pid, signal.SIGKILL)

    def test_dead_model_is_unloaded_and_loaded_again(self):
        self.assertEqual(self.chat()[0], 200)
        self.kill_model_process()
        deadline = time.monotonic() + 3
        while self.status()["value"] == "loaded" and time.monotonic() < deadline:
            time.sleep(0.1)
        status = self.status()
        self.assertEqual(status["value"], "unloaded", "a dead model still called loaded")
        self.assertTrue(status.get("failed"), status)
        self.assertEqual(self.chat()[0], 200, "the next request loads it again")
        self.assertIn("exited unexpectedly", (self.folder / "router.log").read_text())

    def test_request_in_the_moment_it_dies_says_why(self):
        self.assertEqual(self.chat()[0], 200)
        self.kill_model_process()
        code, body = self.chat()
        # Either the health check saw it first and the model was loaded again, or the refused connection says so.
        if code != 200:
            self.assertEqual(code, 503, body)
            self.assertTrue(body["error"]["model_down"], body)
            self.assertIn("not answering", body["error"]["message"])
        self.assertEqual(self.chat()[0], 200)

    def test_a_plain_crash_too(self):
        """Without a process holding its output: the same answers, and the model is running again after."""
        self.assertEqual(self.chat()[0], 200)
        self.kill_model_process(hold_output=False)
        code, body = self.chat()
        if code != 200:
            self.assertEqual(code, 503, body)
            self.assertTrue(body["error"]["model_down"], body)
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.status()["value"], "loaded")


if __name__ == "__main__":
    unittest.main()
