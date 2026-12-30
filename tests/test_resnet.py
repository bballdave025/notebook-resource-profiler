"""Optional CPU integration test. All weights and inputs are synthetic."""

import pytest

from notebook_resource_profiler import ResourceProfiler


def test_resnet50_forward_and_activation_gradient():
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    pytest.importorskip("torch.utils.flop_counter")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(2, threads))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = tv.models.resnet50(weights=None).eval()
            batch = torch.rand(1, 3, 224, 224)
        activation = []
        handle = model.layer4[-1].register_forward_hook(
            lambda mod, args, out: activation.append(out)
        )

        def run():
            scores = model(batch)
            (grad,) = torch.autograd.grad(scores[0, 0], activation.pop())
            return scores.detach(), grad

        try:
            expected, reference = run()
            with ResourceProfiler("forward and activation gradient") as measured:
                actual, gradient = run()
        finally:
            handle.remove()
        assert measured.results["ok"]
        assert actual.shape == (1, 1000) and gradient.shape == (1, 2048, 7, 7)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(gradient, reference, atol=0, rtol=0)
        with (
            torch.no_grad(),
            ResourceProfiler("operator count", level=2, collect_flops=True) as counted,
        ):
            estimated = model(batch)
        torch.testing.assert_close(estimated, expected)
        assert counted.results["total_flops"] > 0
        with torch.inference_mode(), ResourceProfiler(level=2, collect_flops=True) as inference:
            _ = model(batch)
        if not inference.results["flops_by_op"]:
            assert inference.results["total_flops"] is None
            assert inference.results["notes"]
    finally:
        torch.set_num_threads(threads)
