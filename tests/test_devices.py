import json
import sys
from types import SimpleNamespace

import pytest

from notebook_resource_profiler import ResourceProfiler
from notebook_resource_profiler import profiler as impl
from notebook_resource_profiler.__main__ import main


def test_metadata_only(monkeypatch):
    def fail(*args):
        pytest.fail("runtime touched")

    monkeypatch.setattr(impl, "_runtime", fail)
    monkeypatch.setattr(impl, "_run", fail)
    p = ResourceProfiler(level=2, collect_flops=True)
    r = p.diagnose(display=False)
    assert r["mode"] == "inventory" and not r["runtime"]
    assert "torch" in r["packages"] and "intel-openmp" in r["hints"]
    assert r["fields"]["flop_backend"] == "torch"
    with pytest.raises(ValueError):
        p.diagnose(smoke=True)


def test_cli_dry_run(capsys):
    assert main(["--dry-run", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "inventory"
    assert main(["--dry-run", "--level", "0", "--verbose"]) == 0
    text = capsys.readouterr().out
    assert "disabled, no record" in text and "Intel" in text


def test_cli_torch_missing(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert main(["--check"]) == 0
    assert main(["--check", "--device", "cuda"]) == 1
    assert main(["--smoke"]) == 1
    assert main(["--check", "--level", "2", "--flops", "torch"]) == 1
    assert "Tensor smoke test skipped" in capsys.readouterr().out


def test_real_torch_cpu(capsys):
    pytest.importorskip("torch")
    assert main(["--smoke", "--device", "cpu", "--json"]) == 0
    r = json.loads(capsys.readouterr().out)["runtime"]
    assert r["smoke"]["cpu"] is True and "Intel MKL" in r and "Intel XPU" in r


class FakeCuda:
    def __init__(self):
        self.syncs, self.resets = [], []

    def is_available(self):
        return True

    def device_count(self):
        return 2

    def current_device(self):
        return 1

    def memory_allocated(self, i):
        return 2_000_000 if len(self.syncs) > 2 else 1_000_000

    def memory_reserved(self, i):
        return 5_000_000

    def max_memory_allocated(self, i):
        return 3_000_000

    def synchronize(self, i):
        self.syncs.append(i)

    def reset_peak_memory_stats(self, i):
        self.resets.append(i)


def test_multi_gpu_boundaries(monkeypatch):
    cuda = FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with ResourceProfiler(device="cuda", gpu_ids=[1, 0], level=2, reset_cuda_peak=True) as r:
        assert cuda.syncs == [1, 0]
    assert cuda.syncs == [1, 0, 1, 0] and cuda.resets == [1, 0]
    assert r.results["vram_delta_mb"] == 2 and r.results["vram_peak_mb"] is None
    assert r.results["cuda_devices"]["0"]["peak_mb"] == 3
    with ResourceProfiler(device="cuda:1") as r:
        pass
    assert r.results["vram_peak_mb"] is None and cuda.resets == [1, 0]
    for ids in ([], [1, 1], [-1], [2]):
        with pytest.raises(ValueError), ResourceProfiler(device="cuda", gpu_ids=ids):
            pytest.fail("bad ids")


def test_no_cuda_fallback_only_for_auto(monkeypatch):
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    with ResourceProfiler(device="auto") as run:
        pass
    assert run.results["device"] == "cpu"
    with pytest.raises(RuntimeError), ResourceProfiler(device="cuda"):
        pytest.fail("explicit accelerator must not fall back")
