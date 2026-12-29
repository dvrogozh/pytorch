import itertools

import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check, COMPLEX, DTYPES, FLOATS, INTS, layouts, make_data, REDUCED


SMALL = ((), (0,), (1,), (7,), (1023,), (64, 33), (3, 0), (2, 3, 4, 5))
SHAPES = (*SMALL, (5, 1000, 3), (1 << 20,), (3000001,), (2, 1500001))


def reduction_dims(t):
    dims = [None, *range(t.dim())]
    return dims if t.dim() < 2 else [*dims, (0, 1), (0, t.dim() - 1)]


class TestReductions(TestCase):
    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_sum(self, device, dtype, shape):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            # Sums of many values do not fit to the reduced types
            kwargs = {"dtype": torch.float32} if dtype in REDUCED and cpu.numel() > 2000 else {}
            for dim, keepdim in itertools.product(reduction_dims(cpu), (False, True)):
                expected = cpu.sum(dim=dim, keepdim=keepdim, **kwargs)
                check(self, xpu.sum(dim=dim, keepdim=keepdim, **kwargs), expected)

    @dtypes(*DTYPES)
    def test_sum_to_dtype(self, device, dtype):
        cpu = make_data((64, 33), dtype)
        to = torch.complex128 if dtype.is_complex else torch.float64
        check(self, cpu.to(device).sum(1, dtype=to), cpu.sum(1, dtype=to))

    @dtypes(*FLOATS, *COMPLEX)
    @parametrize("shape", SHAPES)
    def test_mean(self, device, dtype, shape):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            if dtype in REDUCED and cpu.numel() > 2000:
                continue
            for dim, keepdim in itertools.product(reduction_dims(cpu), (False, True)):
                check(self, xpu.mean(dim=dim, keepdim=keepdim), cpu.mean(dim=dim, keepdim=keepdim))

    @dtypes(torch.float32, torch.float64)
    def test_random_values(self, device, dtype):
        cpu = torch.rand(1 << 20, dtype=dtype)
        xpu = cpu.to(device)
        check(self, xpu.sum(), cpu.sum(), rtol=1e-5, atol=0)
        check(self, xpu.mean(), cpu.mean(), rtol=1e-5, atol=0)

    @dtypes(*FLOATS, *INTS)
    @parametrize("shape", [s for s in SHAPES if 0 not in s])
    @parametrize("op", ("argmax", "argmin"))
    def test_arg(self, device, dtype, shape, op):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            # Position is not defined if there are a few equal values: compare the values
            index, expected = getattr(xpu, op)(), getattr(cpu, op)()
            self.assertEqual((index.shape, index.dtype), (expected.shape, expected.dtype))
            self.assertEqual(cpu.reshape(-1)[index.item()], cpu.reshape(-1)[expected])
            for dim in range(cpu.dim()):
                index, expected = getattr(xpu, op)(dim, keepdim=True).cpu(), getattr(cpu, op)(dim, keepdim=True)
                self.assertEqual(index.shape, expected.shape)
                self.assertEqual(getattr(xpu, op)(dim).cpu(), index.squeeze(dim))
                self.assertEqual(cpu.gather(dim, index), cpu.gather(dim, expected))

    @dtypes(*FLOATS)
    def test_nan(self, device, dtype):
        for shape in ((7,), (64, 33), (1 << 20,)):
            cpu = make_data(shape, dtype)
            cpu.view(-1)[cpu.numel() // 2] = float("nan")
            xpu = cpu.to(device)
            check(self, xpu.argmax(), cpu.argmax())
            check(self, xpu.sum(), cpu.sum())
            check(self, xpu.max(), cpu.max())

    @dtypes(*FLOATS, *INTS)
    def test_min_max(self, device, dtype):
        for shape in ((1,), (1023,), (64, 33), (5, 1000, 3), (3000001,)):
            for cpu, xpu in layouts(make_data(shape, dtype), device):
                check(self, xpu.min(), cpu.min())
                check(self, xpu.max(), cpu.max())


instantiate_device_type_tests(TestReductions, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
