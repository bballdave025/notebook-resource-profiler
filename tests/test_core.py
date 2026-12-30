import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from notebook_resource_profiler import ResourceProfiler
from notebook_resource_profiler import profiler as impl


def test_export():
    path = Path(__file__).resolve().parents[1] / "tools" / "export.py"
    subprocess.run([sys.executable, str(path), "--check"], check=True)


def test_block_json():
    with ResourceProfiler("demo", verbose=False) as p:
        sum(range(999))
    r = p.results
    assert r["time_sec"] >= 0 and r["cpu_time_sec"] >= 0
    assert r["ok"] and r["ram_peak_mb"] is r["total_flops"] is None
    assert r["vram_delta_mb"] is None and r["cuda_devices"] == {}
    assert set(r) == set(p.diagnose(display=False)["fields"])
    assert json.loads(json.dumps(r, allow_nan=False)) == r


def test_zero_is_noop(monkeypatch, capsys):
    monkeypatch.setattr(impl, "_run", lambda *_: pytest.fail("measurement attempted"))
    p = ResourceProfiler(level=0, device="cuda", collect_flops=True)

    def f():
        return 42

    assert p(f) is f
    with p:
        assert f() == 42
    assert p.results == {} and not capsys.readouterr().out


def test_decorator_reuse():
    p = ResourceProfiler(verbose=False)
    calls = []

    @p.measure("work")
    def work(n):
        """A test function."""
        calls.append(n)
        return 1 / n

    assert work.__name__ == "work" and work.__doc__ == "A test function."
    assert work(2) == 0.5
    first = work.profiler.results
    with pytest.raises(ZeroDivisionError):
        work(0)
    assert first["ok"] and not work.profiler.results["ok"]
    assert work.profiler.results["error_type"] == "ZeroDivisionError"
    assert work(1) == 1 and calls == [2, 0, 1]
    assert work.profiler.results is not first
    assert p.results == {}


def test_recursion():
    @ResourceProfiler(verbose=False)
    def factorial(n):
        return 1 if n == 0 else n * factorial(n - 1)

    assert factorial(5) == 120
    assert factorial.profiler.results["ok"]


def test_deferred_work_rejected():
    async def coroutine():
        pass

    def gen():
        yield 0

    for fn in (coroutine, gen):
        with pytest.raises(TypeError):
            ResourceProfiler()(fn)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"level": 4},
        {"level": True},
        {"flop_backend": "typo"},
        {"ram_poll_interval": 0},
        {"ram_poll_interval": float("nan")},
        {"hourly_rate_usd": -1},
        {"hourly_rate_usd": float("inf")},
        {"name": ""},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        ResourceProfiler(**kwargs)


def test_cost_and_sampler():
    pytest.importorskip("psutil")
    p = ResourceProfiler(level=2, ram_poll_interval=0.005, hourly_rate_usd=3.6, verbose=False)
    with p:
        time.sleep(0.03)
    r = p.results
    assert r["estimated_cost_usd"] == pytest.approx(r["time_sec"] / 1000)
    assert r["ram_samples"] >= 2
    assert r["ram_peak_mb"] >= max(r["ram_total_mb"], r["ram_start_mb"])
    assert not any(t.name == "nrp-rss" for t in threading.enumerate())


def test_exception_private_and_sampler_closed():
    p = ResourceProfiler(level=2, ram_poll_interval=60)
    with pytest.raises(KeyError, match="private"), p:
        raise KeyError("private")
    assert "private" not in json.dumps(p.results)
    assert not any(t.name == "nrp-rss" for t in threading.enumerate())


def test_probe_failure_preserves_user_exception():
    p = ResourceProfiler(verbose=False)
    with pytest.raises(KeyError, match="original"), p:
        p._finish = lambda: 1 / 0
        raise KeyError("original")
    assert p.results["profile_error_type"] == "ZeroDivisionError"


def test_fallback_without_psutil(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with ResourceProfiler(level=2, disk_path=tmp_path / "absent") as p:
        pass
    r = p.results
    assert r["ok"] and r["disk_space_delta_mb"] is None
    assert r["ram_total_mb"] is r["ram_peak_mb"] is r["disk_read_mb"] is None
    assert r["notes"] and r["time_sec"] >= 0


def test_level_one_does_not_load_backends(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with ResourceProfiler(level=1, collect_flops=True, hourly_rate_usd=0.50) as p:
        pass
    assert p.results["total_flops"] is None and p.results["estimated_cost_usd"] is None
    with pytest.raises(ImportError), p.measure("count", level=2):
        pytest.fail("must fail before work")


def test_nested_explicit():
    outer = ResourceProfiler()
    with outer, outer.measure("inner") as inner, pytest.raises(RuntimeError), outer:
        pytest.fail("the same context cannot be active twice")
    assert inner.results["ok"] and outer.results["ok"]


def test_known_io_units_and_signed_deltas():
    m = impl._host_metrics((900, 100, 200, 600), (400, 200, 500, 500), None)
    assert m["ram_delta_mb"] == -0.0005
    assert m["disk_read_mb"] == 0.0001 and m["disk_write_mb"] == 0.0003
    assert m["disk_space_delta_mb"] == -0.0001
