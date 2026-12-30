import json

import pytest

from notebook_resource_profiler import ResourceProfiler


def test_counted_float():
    scalar = pytest.importorskip("counted_float")
    x = scalar.CountedFloat(1.25)
    with ResourceProfiler(level=2, flop_backend="counted_float") as run:
        _ = x * x + x
    assert run.results["total_flops"] == 2
    assert run.results["flops_by_op"] == {"MUL": 1, "ADD": 1}


def test_torch_count_and_unsupported():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch.utils.flop_counter")
    a, b = torch.ones(3, 4), torch.ones(4, 5)
    p = ResourceProfiler(level=2, collect_flops=True, display_flops_table=True)
    with p:
        _ = a @ b
    assert p.results["total_flops"] == 120
    json.dumps(p.results, allow_nan=False)
    with p:
        pass
    assert p.results["total_flops"] is None
    assert p.results["gflops_per_sec"] is None and p.results["notes"]
    with p.measure("off", collect_flops=False) as excluded:
        _ = a @ b
    assert excluded.results["total_flops"] is None and not excluded.results["flops_by_op"]


def test_torch_gradients():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch.utils.flop_counter")
    p = ResourceProfiler(level=2, flop_backend="torch")
    x = torch.arange(12.0).view(3, 4).requires_grad_()
    w = torch.ones(4, 5)
    with p:
        y = x @ w
        (dx,) = torch.autograd.grad(y.sum(), x)
    assert torch.equal(dx, torch.full_like(x, 5.0))
    assert p.results["total_flops"] >= 120


def test_jax_static():
    jnp = pytest.importorskip("jax.numpy")
    report = ResourceProfiler.profile_jax_fn(
        lambda x, w: x @ w, jnp.ones((3, 4)), jnp.ones((4, 5))
    )
    assert report["estimated_flops"] == 120


def test_tf_static():
    tf = pytest.importorskip("tensorflow")
    report = ResourceProfiler.profile_tf_fn(
        lambda x, w: x @ w, tf.TensorSpec([3, 4]), tf.TensorSpec([4, 5])
    )
    assert report["estimated_flops"] == 120
