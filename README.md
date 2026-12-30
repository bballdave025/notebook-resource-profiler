# Notebook Resource Profiler

Measure wall time, CPU time, memory, disk I/O, GPU memory, and optional FLOPs in Python notebooks and scripts with a decorator or context manager.

## Try it

Use Python 3.10 or newer. From a local clone<sup>[1](#note-1)</sup>, install into the interpreter you use for the notebook.

```console
python -m pip install .
```

The basic install uses the standard library. For process memory, I/O and a list of loaded CPU runtimes, use `python -m pip install ".[diagnose]"`. The profiler also uses these libraries if your kernel already has them. Choose your own PyTorch build. Installing this package never selects or replaces Torch.

- [Quickstart](notebooks/00_quickstart.ipynb) runs without external data or weights.
- [Implementation notebook](notebooks/01_resource_profiler.ipynb) defines the complete profiler. Run all its cells to use it without installation.

```python
from notebook_resource_profiler import ResourceProfiler

profiler = ResourceProfiler(level=1, device="cpu")

with profiler.measure("sum of squares") as run:
    total = sum(i * i for i in range(10_000))

print(run.results)

@profiler.measure("scale")
def scale(x):
    return 2 * x

assert scale(7) == 14
print(scale.profiler.results)
```

Use `with ResourceProfiler("work") as run:` or `@ResourceProfiler("work")` directly if you do not need shared settings. Each invocation runs your code once. For generators and asynchronous functions, put an explicit block around iteration or `await`. A decorator exposes its last completed call. Use a separate block per call when you need to retain multiple records.

## Check a machine

The CLI is available as `nrp` or `python -m notebook_resource_profiler`. Each example is independent.

```console
python -m notebook_resource_profiler --dry-run --verbose
```

Preview all ordinary result fields, configuration and missing distributions without importing optional frameworks or initializing accelerators. Package metadata alone cannot establish runtime compatibility.

```console
python -m notebook_resource_profiler --check --verbose
```

Check the current process, volume, Torch build, CUDA or ROCm devices, Intel XPU, Apple MPS, Intel MKL, oneDNN, OpenMP and accessible CPU thread pools. Loaded library names do not establish which kernel executed an operation. XPU and MPS are detection only. Torch CUDA counters are the only supported accelerator counters. OpenVINO, Intel extensions and ONNX Runtime entries are package inventory only.

```console
python -m notebook_resource_profiler --smoke --device cpu --level 2 --flops torch
```

Check the FLOP API and test one tiny matrix product per selected Torch device. Specify `--device cuda:0` for an explicit GPU test. A smoke test does not run your model. Use `--json` for machine-readable output. A requested device, smoke check or enabled counter that fails the runtime check gives exit code 1. Missing unrelated extras are informational. Bad arguments give exit code 2.

In a notebook, run one of these methods. Diagnostics are independent of measurement, do not overwrite the last result, and never install packages.

```python
plan = profiler.diagnose()
runtime = profiler.diagnose(dry_run=False, verbose=True)
test = profiler.diagnose(dry_run=False, smoke=True, display=False)
```

## Choose a level

| Level | Intended use | Scope |
|---|---|---|
| 0 | Off | No measurement, clock, sampler, synchronization or printing. The decorator returns the original function without a profiler attribute. |
| 1 | Normal timing | Elapsed and process CPU seconds, available memory, volume, process I/O and selected Torch device snapshots. No polling or FLOP counting. |
| 2 | Diagnostic run | Level 1 plus sampled RSS where available. Optional operator counting, peak reset and block cost estimate. |

Use `verbose=False` to keep the record without printing it. A block emits one summary by default. `run.summary()` returns the same line and `run.results` is JSON-compatible. Results live in memory. The profiler writes no files or telemetry. If work raises an exception, the profiler re-raises it and records its type without the message. For a measurement failure, inspect `profile_error_type`.

### Time an existing model

Prepare your evaluation model, device and input batch first. For ordinary forward-only inference use a timed block around the model call.

```python
model.eval()
with torch.inference_mode():
    with profiler.measure("forward", device=batch.device) as forward:
        logits = model(batch)
```

Keep gradients enabled when computing activation gradients. Preparation, plotting and logging belong outside the measurement if you want just the model's time. Record whether a timing was cold or warmed up. The profiler does no warmup, normalization or extrapolation.

For diagnostics on a separate example, you can explicitly ask for a FLOP estimate. The following example uses synthetic inputs, independently of the model above.

```python
import torch

a, b = torch.ones(3, 4), torch.ones(4, 5)
with torch.no_grad(), profiler.measure(
    "matrix multiply", level=2, collect_flops=True, display_flops_table=True
) as counted:
    result = a @ b
print(counted.results["total_flops"])  # 120 with PyTorch's convention
```

The Torch counter uses `torch.utils.flop_counter.FlopCounterMode`. It sees supported operators only. Some versions of Torch expose fewer operations under inference mode. No observed supported operations yields a null count and an explanatory note. Counting changes timing. Keep level 1 timings separate from instrumented throughput. The profiler never switches gradient modes.

## Interpret the numbers

- **Time** uses a monotonic performance clock. CPU time includes all threads of this process, and may exceed wall time.
- **RAM** uses process RSS in decimal MB. `ram_total_mb` is the ending resident size. Deltas can be negative. Level 2 samples every 0.05 seconds by default, plus the endpoints. A sampled peak is a lower bound. Use `ram_poll_interval=None` to turn polling off. Child processes are excluded.
- **Storage** uses process byte counters as reported by the OS. Caching and platform semantics affect them. `disk_path` chooses a filesystem for measuring the net change in used space across that volume, including other processes. Use `disk_path=None` to disable it.
- **GPU** defaults to CPU. Set `device="auto"` for the current CUDA device if available, or request `"cuda:0"` explicitly. Select multiple devices with `device="cuda", gpu_ids=(0, 1)`. The profiler synchronizes selected devices at both boundaries. Allocator counters cover this process's PyTorch allocations. Level 2 with `reset_cuda_peak=True` resets shared allocator peak statistics. Avoid overlapping resets. Per-device peaks occur at different times, so a combined peak is omitted.
- **FLOPs** default to off. At level 2 use `collect_flops=True`, `flop_backend="torch"` or `flop_backend="auto"` for Torch. For specially wrapped scalar inputs use `flop_backend="counted_float"` and the `scalar` extra. Ordinary Python floats and NumPy arrays are outside that counter. `collect_flops=False` disables either backend.
- **Static estimates** are separate from elapsed runs. `ResourceProfiler.profile_jax_fn(fn, *args)` lowers a JAX function. `ResourceProfiler.profile_tf_fn(fn, *specs)` analyzes a TensorFlow graph with concrete TensorSpecs. Install the corresponding framework separately. Use pure functions because tracing can execute Python side effects. Counts may omit unsupported operators or depend on optimization and shape information.
- **Pricing** is opt-in at level 2. Supply `hourly_rate_usd` for the whole instance. The estimate is elapsed seconds times the hourly rate divided by 3,600. It excludes startup, idle time, minimum charges, data transfer and storage. The package contacts no pricing service.
- **Unavailable data** appears as null or an empty device/operator mapping. Check `notes` for probe failures. For reproducibility, save your own framework versions, device, data and model identifiers alongside the measurement.

## Development

The implementation notebook is the source for the package module. Keep execution outputs private. Edit its tagged code cells, then export and verify them.

```console
python tools/export.py
```

```console
python tools/export.py --check
```

Install the package and test dependencies after exporting.

```console
python -m pip install ".[test,notebook]"
```

```console
python -I -m pytest -q -rs
```

Tests run the installed package, execute both notebooks in separate in-process Jupyter kernels and use synthetic inputs. Framework checks skip when their optional dependencies are absent. CUDA boundary tests use a simulated two-device backend. The optional ResNet-50 test constructs random weights locally and compares predictions and activation gradients with and without profiling.

---

## Notes

### Note 1
### How to clone

Go up to the green code button from the main repo page to copy-paste the commands below, or use them from here. Use one of four (plus?) ways to get the code.

- 1 . Easiest is to use HTTP and use the HTTPS authentication (credential entry.)
   - 1.1. From terminal/prompt, in the location you want the profiler, `git clone https://github.com/bballdave025/notebook-resource-profiler.git`
   - 1.2. Enter GitHub username and password, then two factor authentication information if 2FA is set up.
- 2 . Most common among developers (I actually don't have the statistics, but I'm pretty sure about the statement) is to use SSH authentication
   - 2.1. Make sure you have your local SSH keys generated, the relevant file content uploaded to GitHub, and any other SSH setup complete. (Search online or with an LLM AI Assistant for "Set up SSH for GitHub".)
   - 2.2. From terminal/prompt, in the location you want the profiler, `git clone git@github.com:bballdave025/notebook-resource-profiler.git`.
- 3 . If you know what you're doing and/or want to use one of these other options, use and/or search or ask for how to use
   - 3.1. GitHub CLI
   - 3.2. Download ZIP
   3.3. (I don't know if "Open in GitHub Copilot app" or "Open in GitHub Desktop" allow you to use the code.)

