# SPDX-License-Identifier: Apache-2.0
"""Optional synthetic matvec measurements on the GPUs with the VRAM tier (CUDA, ROCm). No model is
loaded or executed."""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from chelaserver.machine.characteristics import Characteristics
from chelaserver.machine.identity import TIER_BACKENDS, Host
from chelaserver.machine.probes import ProbeError, Probes, compute_rows
from chelaserver.strategy.inputs import RuntimeFacts

# The variable that leaves one GPU, by its UUID, to a probe of each backend's runtime; the probe
# then names it device 0 of the backend.
VISIBLE = {"CUDA": "CUDA_VISIBLE_DEVICES", "ROCm": "ROCR_VISIBLE_DEVICES"}
FORMATS = "Q8_0,Q4_0,Q4_K,Q5_K,Q6_K,Q2_K,MXFP4,F16,BF16"
# Under Windows WDDM, idle desktop apps (Explorer, Edge WebView, OneDrive) can appear in
# nvidia-smi's compute-apps list with 0% utilization; treat <= 10% utilization as idle there.
WINDOWS_IDLE_MAX_UTIL_PCT = 10


def _nvidia_utilization(host: Optional[Host], uuid: str) -> Optional[int]:
    if host is None or not host.which("nvidia-smi"):
        return None
    result = host.command(
        [
            "nvidia-smi",
            "--query-gpu=uuid,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if result.returncode:
        return None
    want = uuid.strip().lower()
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0].lower() == want and fields[1].isdigit():
            return int(fields[1])
    return None


def measure_decode_compute(
    value: Characteristics,
    probes: Probes,
    runtime: RuntimeFacts,
    progress: Callable[[str], None],
    force: bool = False,
    *,
    host: Optional[Host] = None,
) -> Characteristics:
    result = copy.copy(value)
    result["gpus"] = copy.deepcopy(value["gpus"])
    changed = False
    states = {gpu.uuid: gpu for gpu in runtime.gpus or ()}
    backends = {
        gpu["uuid"]: gpu["backend"]
        for gpu in value["identity"]["hard"]["gpus"]
        if gpu["backend"] in TIER_BACKENDS
    }
    binary = Path(dict(probes.paths).get("cpu", ""))
    digest = hashlib.sha256(binary.read_bytes()).hexdigest() if binary.is_file() else "unknown"
    platform = value["identity"]["hard"]["platform"]
    for gpu in result["gpus"]:
        backend = backends.get(gpu["uuid"])
        if backend is None:
            continue
        method = (
            f"chelaserver-cpuprobe/2 {backend} matvec; rotated 256 MiB; tokens=1; formats={FORMATS}"
        )
        measurement = gpu.get("decode_compute_measurement")
        cached = (
            gpu.get("decode_compute")
            and digest != "unknown"
            and gpu.get("decode_compute_probe_sha256") == digest
            and measurement is not None
            and measurement["method"] == method
        )
        if cached and not force:
            continue
        state = states.get(gpu["uuid"])
        if state is None:
            raise ProbeError(f"synthetic {backend} profiling requires an idle, visible GPU")
        if state.processes:
            if platform == "windows" and backend == "CUDA":
                util = _nvidia_utilization(host, gpu["uuid"])
                if util is not None and util <= WINDOWS_IDLE_MAX_UTIL_PCT:
                    progress(
                        f"{gpu['name']} lists {state.processes} GPU process(es) at {util}% "
                        "utilization under WDDM; continuing"
                    )
                elif util is not None:
                    raise ProbeError(
                        f"synthetic {backend} profiling requires an idle, visible GPU "
                        f"({gpu['name']} is at {util}% utilization with "
                        f"{state.processes} process(es))"
                    )
                else:
                    raise ProbeError(
                        f"synthetic {backend} profiling requires an idle, visible GPU "
                        f"({gpu['name']} reports {state.processes} process(es) and utilization "
                        "could not be read; on Windows desktop apps may appear in nvidia-smi)"
                    )
            else:
                raise ProbeError(
                    f"synthetic {backend} profiling requires an idle, visible GPU "
                    f"({gpu['name']} reports {state.processes} active compute process(es))"
                )
        if state.free_bytes is None or state.free_bytes < 1 << 30:
            raise ProbeError(f"synthetic {backend} profiling requires at least 1 GiB free VRAM")
        progress(f"measuring synthetic decode matrices on {gpu['name']} (no model inference)")
        env = dict(probes.environ, **{VISIBLE[backend]: gpu["uuid"]})
        device = backend + "0"
        isolated = Probes(probes.paths, probes.runner, env)
        started = time.monotonic()
        rows = []
        # Use one square and a pair of transposed rectangles for every target. Rotated
        # weights keep the working set above GPU L2. Each point reports median and IQR.
        for outputs, inputs in ((4096, 4096), (2304, 5120), (5120, 2304)):
            report = isolated.run(
                "cpu",
                [
                    "--backend",
                    device,
                    "--threads",
                    "1",
                    "--tokens",
                    "1",
                    "--rows",
                    str(outputs),
                    "--cols",
                    str(inputs),
                    "--formats",
                    FORMATS,
                    "--min-seconds",
                    "0.25",
                ],
            )
            if report.get("backend") != device:
                raise ProbeError(f"probe did not confirm the requested {backend} backend")
            rows.extend(compute_rows(report))
        if not rows:
            raise ProbeError(f"no synthetic {backend} matrix measurements returned")
        changed = True
        gpu["decode_compute"] = rows
        gpu["decode_compute_probe_sha256"] = digest
        gpu["decode_compute_measurement"] = {
            "measured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": time.monotonic() - started,
            "method": method,
            "status": "ok",
            "detail": "Synthetic weights; shapes 4096x4096,2304x5120,5120x2304; "
            "no model inference; probe build: " + digest,
        }
    return result if changed else value
