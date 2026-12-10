# Apple Silicon deployment

Apple Silicon uses the same `chela-server serve` and `cli` commands and typed
settings contract as Linux, and the same static settings for each launch.

```sh
cmake --preset macos-metal
cmake --build build-macos-metal --target chelaserver --parallel 4
python3 -m pip install ./framework
python3 scripts/engine-resources.py --build build-macos-metal --output engine-resources.json
chela-server serve --help
```

Use `--resources engine-resources.json` and `-m` pointing to the first GGUF
shard. All shards must be present. The launch picks the `dsv`, `muse`,
`qwen4exp` or `qwen35moe` profile from the GGUF's architecture, and each launch writes to a new
run directory. Settings are optional. See the
[quick start](quickstart.md#prepare-a-launch).

The engine reads the routed experts from the GGUF shards themselves, indexed from
their headers, without copying model weights. It selects the matching chat template from the deployment
resources; `qwen4exp` and `qwen35moe` keep the template embedded in their GGUF. The server runs
the same SSD executor as on Linux: Metal computes the dense layers and the CPU
sink reads and computes every routed expert, with its RAM cache sized within
the process envelope (`host.budget_mib`, or the machine's physical memory;
see [configuration](configuration.md)). There is no GPU expert tier on macOS.
The launch chooses the decode `-t` and prefill `-tb` thread counts; macOS cannot
pin threads to CPUs, and `cpu.io_cpus` is only validated. Model-specific memory envelopes need
measured memory evidence and are not inferred from machine RAM alone.

Earlier environment-driven launch scripts are not supported interfaces. Copies
kept under `framework/tests/fixtures` are test inputs only; do not run them as
production commands. See [deployment resources](engine-resources.md) for a wheel
installation that works without a checkout and
[measurement tools](../bench/README.md) for separate numerical and
performance evidence.
