# Generated from notebooks/01_resource_profiler.ipynb by tools/export.py
"""Resource measurement for synchronous Python blocks and functions."""

import contextlib
import functools
import inspect
import math
import shutil
import threading
import time
from dataclasses import dataclass, field, replace

_MB = 1_000_000


def _probe(notes, label, read):
    try:
        return read()
    except Exception as exc:  # noqa: BLE001 - Optional probes report failures without stopping user code.
        notes.append(f"{label} unavailable ({type(exc).__name__})")
        return None


def _process():
    import psutil

    return psutil.Process()


def _mb(value):
    return None if value is None else value / _MB


def _delta(start, end):
    return None if start is None or end is None else _mb(end - start)


def _snapshot(proc, path, notes):
    rss = io = used = None
    if proc is not None:
        rss = _probe(notes, "RSS", lambda: proc.memory_info().rss)
        io = _probe(notes, "process I/O", lambda: proc.io_counters())
    if path is not None:
        used = _probe(notes, "volume", lambda: shutil.disk_usage(path).used)
    return rss, getattr(io, "read_bytes", None), getattr(io, "write_bytes", None), used


def _host_metrics(start, end, sampler):
    return {
        "ram_start_mb": _mb(start[0]),
        "ram_total_mb": _mb(end[0]),
        "ram_delta_mb": _delta(start[0], end[0]),
        "ram_peak_mb": _mb(sampler.peak) if sampler is not None else None,
        "ram_samples": sampler.samples if sampler is not None else 0,
        "disk_read_mb": _delta(start[1], end[1]),
        "disk_write_mb": _delta(start[2], end[2]),
        "disk_space_delta_mb": _delta(start[3], end[3]),
    }


class _Sampler:
    def __init__(self, proc, interval, notes):
        self.proc, self.interval, self.notes = proc, interval, notes
        self.peak = None
        self.samples = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._poll, name="nrp-rss", daemon=True)

    def observe(self, rss):
        if rss is not None:
            self.samples += 1
            self.peak = rss if self.peak is None else max(self.peak, rss)

    def _poll(self):
        while not self.done.wait(self.interval):
            rss = _probe(self.notes, "RSS sampling", lambda: self.proc.memory_info().rss)
            if rss is None:
                return
            self.observe(rss)

    def stop(self):
        self.done.set()
        self.thread.join()


def _cuda_devices(device, gpu_ids):
    device = str(device)
    if device == "cpu":
        if gpu_ids is not None:
            raise ValueError("Use device='cuda' when specifying gpu_ids")
        return None, ()
    if device not in ("auto", "cuda") and not device.startswith("cuda:"):
        raise ValueError("Expected cpu, auto, cuda, or cuda:N")
    try:
        from torch import cuda
    except ImportError:
        if device == "auto" and gpu_ids is None:
            return None, ()
        raise
    if not cuda.is_available():
        if device == "auto" and gpu_ids is None:
            return None, ()
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.startswith("cuda:"):
        if not device[5:].isdigit():
            raise ValueError("Expected cuda:N with a nonnegative integer N")
        if gpu_ids is not None:
            raise ValueError("Choose cuda:N or gpu_ids, not both")
        gpu_ids = (int(device.split(":")[1]),)
    ids = (cuda.current_device(),) if gpu_ids is None else tuple(gpu_ids)
    if not ids or any(type(i) is not int or not 0 <= i < cuda.device_count() for i in ids):
        raise ValueError("Invalid CUDA device IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate CUDA device IDs")
    return cuda, ids


def _sync(cuda, ids):
    for i in ids:
        cuda.synchronize(i)


def _gpu_metrics(cuda, start, reset):
    devices = {}
    for i, before in start.items():
        after = cuda.memory_allocated(i)
        devices[str(i)] = {
            "allocated_mb": _mb(after),
            "delta_mb": _delta(before, after),
            "reserved_mb": _mb(cuda.memory_reserved(i)),
            "peak_mb": _mb(cuda.max_memory_allocated(i)) if reset else None,
        }
    return {
        "cuda_devices": devices,
        "vram_delta_mb": sum(d["delta_mb"] for d in devices.values()) if devices else None,
        "vram_peak_mb": next(iter(devices.values()))["peak_mb"] if len(devices) == 1 else None,
    }


def _counter(backend):
    if backend == "torch":
        from torch.utils.flop_counter import FlopCounterMode

        return FlopCounterMode(display=False)
    if backend == "counted_float":
        from counted_float import FlopCountingContext

        return FlopCountingContext()
    return contextlib.nullcontext()


def _counts(backend, counter):
    if backend == "torch":
        by_op = counter.get_flop_counts().get("Global", {})
        return int(counter.get_total_flops()), {str(k): int(v) for k, v in by_op.items()}
    if backend == "counted_float":
        counts = counter.flop_counts()
        return int(counts.total_count()), {
            k.name: int(v) for k, v in counts.as_dict().items() if v
        }
    return None, {}


def _flop_metrics(backend, counter, seconds, notes):
    result = _probe(notes, "FLOP counts", lambda: _counts(backend, counter))
    count, ops = result if result is not None else (None, {})
    if backend != "none" and count == 0 and not ops:
        count = None
        notes.append("No supported FLOPs observed. Check backend coverage and execution mode.")
    giga = None if count is None else count / 1e9
    return {
        "flop_backend": backend,
        "total_flops": count,
        "flops_by_op": ops,
        "gflops": giga,
        "gflops_per_sec": giga / seconds if giga is not None and seconds > 0 else None,
    }


def _run(config, stack):
    # All startup happens here. A missing requested backend fails before user work.
    notes = []
    backend = config._backend()
    counter = _counter(backend)
    cuda, ids = _cuda_devices(config.device, config.gpu_ids)
    proc = _probe(notes, "psutil", _process)
    detailed = config.level == 2
    reset = detailed and config.reset_cuda_peak
    _sync(cuda, ids)
    if reset:
        for i in ids:
            cuda.reset_peak_memory_stats(i)
    gpu_start = {i: cuda.memory_allocated(i) for i in ids}
    sampler = None
    if detailed and proc is not None and config.ram_poll_interval is not None:
        sampler = _Sampler(proc, config.ram_poll_interval, notes)
    start = _snapshot(proc, config.disk_path, notes)
    if sampler is not None:
        sampler.observe(start[0])
        sampler.thread.start()
        stack.callback(sampler.stop)
    stack.enter_context(counter)
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    def finish():
        _sync(cuda, ids)
        seconds = time.perf_counter() - wall_start
        cpu = time.process_time() - cpu_start
        end = _snapshot(proc, config.disk_path, notes)
        gpu = _gpu_metrics(cuda, gpu_start, reset)
        return seconds, cpu, end, gpu

    def report(reading):
        seconds, cpu, end, gpu = reading
        if sampler is not None:
            sampler.observe(end[0])
        rate = config.hourly_rate_usd if detailed else None
        return {
            "name": config.name,
            "level": config.level,
            "device": "cuda" if ids else "cpu",
            "time_sec": seconds,
            "cpu_time_sec": cpu,
            **_host_metrics(start, end, sampler),
            **gpu,
            **_flop_metrics(backend, counter, seconds, notes),
            "ram_poll_interval_sec": config.ram_poll_interval if sampler else None,
            "hourly_rate_usd": rate,
            "estimated_cost_usd": seconds * rate / 3600 if rate is not None else None,
            "notes": list(dict.fromkeys(notes)),
        }

    return finish, report


@dataclass
class ResourceProfiler:
    """Measure synchronous work, keeping one JSON-compatible result in memory."""

    name: str = "Block"
    device: object = "cpu"
    level: int = 1
    gpu_ids: tuple[int, ...] | None = None
    disk_path: object = "."
    ram_poll_interval: float | None = 0.05
    reset_cuda_peak: bool = False
    flop_backend: str = "none"
    collect_flops: bool | None = None
    display_flops_table: bool = False
    hourly_rate_usd: float | None = None
    verbose: bool = True
    results: dict = field(default_factory=dict, init=False, repr=False)
    _active: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if type(self.level) is not int or self.level not in (0, 1, 2):
            raise ValueError("level must be 0, 1, or 2")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Use a nonempty name")
        if self.flop_backend not in ("none", "auto", "torch", "counted_float"):
            raise ValueError("Unknown flop_backend")
        if self.gpu_ids is not None:
            self.gpu_ids = tuple(self.gpu_ids)
        if self.hourly_rate_usd is not None:
            self.hourly_rate_usd = float(self.hourly_rate_usd)
        if self.ram_poll_interval is not None:
            self.ram_poll_interval = float(self.ram_poll_interval)
        interval = self.ram_poll_interval
        if interval is not None and (
            not math.isfinite(interval) or not 0 < interval <= threading.TIMEOUT_MAX
        ):
            raise ValueError("Use a positive, finite polling interval in seconds or None")
        rate = self.hourly_rate_usd
        if rate is not None and (not math.isfinite(rate) or rate < 0):
            raise ValueError("Use a nonnegative, finite hourly rate in USD")

    def _backend(self):
        if self.level != 2 or self.collect_flops is False:
            return "none"
        if self.flop_backend == "auto" or (self.collect_flops and self.flop_backend == "none"):
            return "torch"
        return self.flop_backend

    def measure(self, name, **overrides):
        """Make an independent block or decorator with the same settings."""
        return replace(self, name=name, **overrides)

    def __call__(self, fn):
        if self.level == 0:
            return fn
        for check in (
            inspect.iscoroutinefunction,
            inspect.isgeneratorfunction,
            inspect.isasyncgenfunction,
        ):
            if check(fn) or (callable(fn) and check(fn.__call__)):
                raise TypeError("Use an explicit with block around iteration or await")

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            run = replace(self)
            try:
                with run:
                    return fn(*args, **kwargs)
            finally:
                self.results = run.results

        wrapped.profiler = self
        return wrapped

    def __enter__(self):
        if self._active:
            raise RuntimeError("For nested blocks, use profiler.measure(name)")
        self.results = {}
        if self.level == 0:
            return self
        with contextlib.ExitStack() as setup:
            self._finish, self._report = _run(self, setup)
            self._stack = setup.pop_all()
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._active:
            return False
        status = {"ok": exc_type is None, "error_type": exc_type.__name__ if exc_type else None}
        try:
            try:
                reading = self._finish()
            finally:
                self._stack.__exit__(exc_type, exc, tb)
            self.results = {**self._report(reading), **status}
        except BaseException as probe_error:
            self.results = {
                "name": self.name,
                **status,
                "ok": False,
                "profile_error_type": type(probe_error).__name__,
            }
            if exc_type is None:
                raise
        finally:
            self._active = False
            del self._stack, self._finish, self._report
        if self.verbose:
            try:
                print(self.summary())
                if self.display_flops_table:
                    for op, count in sorted(self.results.get("flops_by_op", {}).items()):
                        print(f"  {op:<32} {count:>16,}")
            except Exception as display_error:  # noqa: BLE001 - Keep user results if output is closed.
                self.results.setdefault("notes", []).append(type(display_error).__name__)
        return False

    def summary(self):
        """Return a single line. The complete record is available as .results."""
        r = self.results
        if not r:
            return "No measurement"
        fields = [r["name"], "OK" if r["ok"] else "FAILED"]
        for key, label, fmt in (
            ("time_sec", "wall s", ".6f"),
            ("cpu_time_sec", "CPU s", ".6f"),
            ("ram_delta_mb", "RSS delta MB", "+.3f"),
            ("ram_peak_mb", "sampled RSS peak MB", ".3f"),
            ("vram_delta_mb", "CUDA delta MB", "+.3f"),
            ("gflops", "GFLOP", ".6g"),
            ("estimated_cost_usd", "estimated USD", ".6g"),
        ):
            if r.get(key) is not None:
                fields.append(f"{label} {r[key]:{fmt}}")
        if r.get("notes"):
            fields.extend(r["notes"])
        return " | ".join(fields)

    def diagnose(self, *, dry_run=True, smoke=False, verbose=True, display=True):
        """Return a capability report. The default reads distribution metadata only."""
        report = _diagnose(self, dry_run, smoke)
        if display:
            print(_format_report(report, verbose))
        return report

    @staticmethod
    def profile_jax_fn(fn, *args, **kwargs):
        """Estimate FLOPs by lowering a traceable JAX function. Use pure functions."""
        import jax

        analysis = jax.jit(fn).lower(*args, **kwargs).cost_analysis()
        count = analysis.get("flops") if isinstance(analysis, dict) else None
        return {"source": "jax_lowering", "estimated_flops": int(count) if count else None}

    @staticmethod
    def profile_tf_fn(fn, *specs):
        """Estimate graph float operations from TensorFlow TensorSpecs."""
        import tensorflow as tf

        graph = tf.function(fn).get_concrete_function(*specs).graph
        options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        options["output"] = "none"
        stats = tf.compat.v1.profiler.profile(graph=graph, cmd="op", options=options)
        count = getattr(stats, "total_float_ops", None)
        return {"source": "tensorflow_graph", "estimated_flops": int(count) if count else None}


_PACKAGES = {
    "psutil": "RSS and process I/O. Install the process extra if missing.",
    "torch": "CUDA or ROCm counters and optional Torch FLOPs. Use a build for your hardware.",
    "torchvision": "Optional vision models. The profiler does not require this package.",
    "numpy": "Optional array stack. NumPy operations are not counted by Torch.",
    "threadpoolctl": "Lists loaded BLAS and OpenMP runtimes during a runtime check.",
    "mkl": "Intel MKL distribution. Torch may bundle MKL independently.",
    "mkl-service": "Optional Intel MKL controls. No install needed for profiling.",
    "intel-openmp": "Intel OpenMP runtime distribution. May be bundled instead.",
    "intel-extension-for-pytorch": "Optional Intel extension. Presence alone does not enable XPU.",
    "openvino": "Intel OpenVINO runtime. Detection only, no device counters.",
    "onnxruntime": "ONNX Runtime CPU distribution. No operator counting.",
    "onnxruntime-gpu": "ONNX Runtime GPU distribution. No device counters.",
    "counted-float": "Wrapped scalar arithmetic only. Install the scalar extra for this backend.",
    "jax": "Optional separate static estimate via profile_jax_fn.",
    "tensorflow": "Optional separate static estimate via profile_tf_fn.",
    "tensorflow-cpu": "Alternative CPU distribution for profile_tf_fn.",
    "tensorflow-intel": "Alternative Intel distribution for profile_tf_fn.",
}


def _installed(notes):
    from importlib import metadata

    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
        except Exception as exc:  # noqa: BLE001 - Optional probes report failures without stopping user code.
            versions[name] = None
            notes.append(f"{name} metadata unavailable ({type(exc).__name__})")
    return versions


def _torch_runtime(torch, notes):
    runtime = {"torch": str(torch.__version__)}
    runtime["CUDA build"] = getattr(torch.version, "cuda", None)
    runtime["ROCm build"] = getattr(torch.version, "hip", None)
    for label, attr in (
        ("Intel MKL", "mkl"),
        ("oneDNN / MKLDNN", "mkldnn"),
        ("OpenMP", "openmp"),
        ("Apple MPS", "mps"),
    ):
        library = getattr(torch.backends, attr, None)
        if library is None or not hasattr(library, "is_available"):
            runtime[label] = None
        else:
            runtime[label] = _probe(notes, label, library.is_available)
    for label, attr in (("CUDA / ROCm", "cuda"), ("Intel XPU", "xpu")):
        api = getattr(torch, attr, None)
        available = (
            _probe(notes, label, api.is_available) if hasattr(api, "is_available") else None
        )
        runtime[label] = available
        if available:
            n = _probe(notes, label + " device count", api.device_count)
            runtime[label + " devices"] = [
                _probe(notes, label + " name", lambda api=api, i=i: str(api.get_device_name(i)))
                for i in range(n or 0)
            ]

    def find_counter():
        from torch.utils.flop_counter import FlopCounterMode

        return FlopCounterMode is not None

    runtime["Torch FLOP API"] = _probe(notes, "Torch FLOP API", find_counter)
    return runtime


def _smoke(torch, selected):
    # The CPU readback waits for completion and checks arithmetic without changing the RNG.
    x = torch.ones((2, 2), device=selected)
    return (x @ x).cpu().tolist() == [[2.0, 2.0], [2.0, 2.0]]


def _runtime(config, smoke, notes):
    import importlib

    runtime = {}
    proc = _probe(notes, "psutil", _process)
    snapshot = _snapshot(proc, config.disk_path, notes)
    runtime["RSS"] = snapshot[0] is not None
    runtime["process I/O"] = None not in snapshot[1:3]
    runtime["volume"] = snapshot[3] is not None
    torch = _probe(notes, "torch", lambda: importlib.import_module("torch"))
    if torch is not None:
        runtime.update(_torch_runtime(torch, notes))
    if config._backend() == "counted_float":
        runtime["scalar API"] = _probe(
            notes, "scalar API", lambda: _counter("counted_float") is not None
        )
    device = str(config.device)
    if device in ("mps", "xpu") or device.startswith("xpu:"):
        notes.append(
            "Detection only. This device has no timing synchronization or memory backend."
        )
        selection = None
    else:
        selection = _probe(
            notes, "selected device", lambda: _cuda_devices(device, config.gpu_ids)
        )
    if selection is not None:
        ids = selection[1]
        runtime["selected"] = [f"cuda:{i}" for i in ids] or ["cpu"]
    if smoke:
        runtime["smoke"] = {}
        if torch is None or selection is None:
            notes.append("Tensor smoke test skipped. Check Torch and the requested device.")
        else:
            for device_id in runtime["selected"]:
                runtime["smoke"][device_id] = _probe(
                    notes, device_id, lambda device_id=device_id: _smoke(torch, device_id)
                )

    def loaded():
        import threadpoolctl

        return [
            {k: item.get(k) for k in ("internal_api", "prefix", "num_threads", "version")}
            for item in threadpoolctl.threadpool_info()
        ]

    runtime["loaded CPU libraries"] = _probe(notes, "threadpoolctl", loaded)
    return runtime


def _outline(config, versions, runtime, dry):
    fields = {}

    def group(names, state):
        fields.update(dict.fromkeys(names.split(), state))

    def availability(label, package):
        if dry:
            return (
                "planned, runtime unchecked"
                if versions[package]
                else f"check installation of {package}"
            )
        return "available" if runtime.get(label) else f"unavailable, check {label}"

    rss = availability("RSS", "psutil")
    detailed = config.level == 2
    is_cpu = str(config.device) == "cpu" or runtime.get("selected") == ["cpu"]
    gpu = "CPU selected" if is_cpu else "requires a compatible Torch CUDA or ROCm device"
    if runtime.get("selected") and not is_cpu:
        gpu = "selected PyTorch allocator"
    group("name level device ok error_type notes", "record metadata")
    group("time_sec cpu_time_sec", "standard clocks")
    group("ram_start_mb ram_total_mb ram_delta_mb", rss)
    group(
        "ram_peak_mb ram_samples ram_poll_interval_sec",
        rss if detailed and config.ram_poll_interval else "enable level 2 and an RSS interval",
    )
    group("disk_read_mb disk_write_mb", availability("process I/O", "psutil"))
    volume = (
        "path unchecked"
        if dry
        else ("available" if runtime.get("volume") else "volume unavailable")
    )
    group("disk_space_delta_mb", volume if config.disk_path is not None else "volume disabled")
    group("cuda_devices vram_delta_mb", gpu)
    peak = (
        gpu
        if detailed and config.reset_cuda_peak
        else "requires CUDA, level 2 and reset_cuda_peak=True"
    )
    if config.gpu_ids and len(config.gpu_ids) > 1 and detailed and config.reset_cuda_peak:
        peak = "see per-device peaks in cuda_devices"
    group("vram_peak_mb", peak)
    group("flop_backend", config._backend())
    backend = config._backend()
    status = "enable level 2 and request a FLOP backend"
    if backend == "torch":
        status = availability("Torch FLOP API", "torch")
    if backend == "counted_float":
        status = availability("scalar API", "counted-float")
    group("total_flops flops_by_op gflops gflops_per_sec", status)
    group(
        "hourly_rate_usd estimated_cost_usd",
        "block estimate"
        if detailed and config.hourly_rate_usd is not None
        else "requires level 2 and hourly_rate_usd",
    )
    if config.level == 0:
        fields = dict.fromkeys(fields, "disabled, no record")
    elif not dry and not runtime.get("selected"):
        fields = dict.fromkeys(fields, "blocked by unavailable device selection")
    return fields


def _diagnose(config, dry_run, smoke):
    if dry_run and smoke:
        raise ValueError("Use dry_run=False for an explicit smoke test")
    notes = []
    packages = _installed(notes)
    runtime = {} if dry_run else _runtime(config, smoke, notes)
    return {
        "mode": "inventory" if dry_run else "smoke" if smoke else "runtime",
        "device": str(config.device),
        "level": config.level,
        "packages": packages,
        "hints": dict(_PACKAGES),
        "runtime": runtime,
        "fields": _outline(config, packages, runtime, dry_run),
        "notes": notes,
        "limits": [
            "Package metadata can miss bundled libraries. Availability does not prove use.",
            "XPU and MPS detection only. GPU memory and synchronization use torch.cuda.",
            "No GPU utilization, power, child-process totals or actual provider bills.",
            "A sampled peak may miss short spikes. FLOP counts cover supported operations only.",
        ],
    }


def _format_report(report, verbose=True):
    lines = [f"Profiler {report['mode']} | level {report['level']} | {report['device']}"]
    if report["mode"] == "inventory":
        lines.append("Metadata only. No runtime or device was tested.")
    if verbose:
        lines.append("\nInstalled distributions")
        for lib, version in report["packages"].items():
            lines.append(f"  {lib}  {version or 'unlisted'}  {report['hints'][lib]}")
    if report["runtime"]:
        lines.append("\nRuntime checks")
        for key, value in report["runtime"].items():
            lines.append(f"  {key}  {value if value is not None else 'unavailable'}")
    lines.append("\nMeasurement outline")
    groups = {}
    for key, state in report["fields"].items():
        groups.setdefault(state, []).append(key)
    for state, keys in groups.items():
        lines.append(f"  {', '.join(keys)}  ->  {state}")
    lines.extend("  * " + item for item in report["notes"])
    if verbose:
        lines.extend("  * " + item for item in report["limits"])
    return "\n".join(lines)
