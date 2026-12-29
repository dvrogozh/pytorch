import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check


FUNCTIONS = {
    "square": lambda x, y: (x * x + y).sum(),
    "mul": lambda x, y: (x * y + x).sum(),
    "mean": lambda x, y: (x * y).mean(),
    "mse": lambda x, y: ((x - y) * (x - y)).mean(),
    "dim": lambda x, y: ((x * y).sum(0) * y[0]).sum(),
    "broadcast": lambda x, y: (x * y[:1] + y[:, :1]).sum(),
    "div": lambda x, y: (x / y).sum(),
    "neg": lambda x, y: (-x * y).sum(),
    "abs": lambda x, y: (x - y).abs().sum(),
    "reuse": lambda x, y: ((x + y) * x * y).sum(),
    "view": lambda x, y: (x.reshape(-1) * y.reshape(-1))[::2].sum(),
    "max": lambda x, y: (x * y).max(),
    "min": lambda x, y: (x * y).min(),
}


def value_and_grads(function, *inputs):
    inputs = [t.clone().requires_grad_() for t in inputs]
    value = function(*inputs)
    value.backward()
    return value.detach(), *(t.grad for t in inputs)


class TestAutograd(TestCase):
    @dtypes(torch.float32, torch.float64)
    @parametrize("name", tuple(FUNCTIONS))
    def test_grad(self, device, dtype, name):
        rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-11, 1e-12)
        for shape in ((1, 1), (7, 5), (64, 33), (300, 1000)):
            x, y = torch.rand(shape, dtype=dtype) + 0.5, torch.rand(shape, dtype=dtype) + 0.5
            expected = value_and_grads(FUNCTIONS[name], x, y)
            for a, e in zip(value_and_grads(FUNCTIONS[name], x.to(device), y.to(device)), expected, strict=True):
                check(self, a, e, rtol=rtol, atol=atol)

    def test_fit_linear(self, device):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0], [2.0, 0.0]], device=device)
        target = torch.tensor([5.0, 11.0, 19.0, 2.0], device=device)
        w = torch.zeros(2, device=device, requires_grad=True)
        for _ in range(2000):
            error = (x * w).sum(1) - target
            (error * error).mean().backward()
            with torch.no_grad():
                w -= 0.03 * w.grad
            w.grad.zero_()
        check(self, w.detach(), torch.tensor([1.0, 2.0]), rtol=0, atol=1e-3)


instantiate_device_type_tests(TestAutograd, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
