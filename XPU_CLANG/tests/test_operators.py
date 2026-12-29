import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check, COMPLEX, DTYPES, FLOATS, INTS, layouts, make_data, REDUCED


SHAPES = ((1,), (7,), (1023,), (64, 33), (5, 1000, 3), (1 << 20,), (3000001,))


class TestOperators(TestCase):
    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_arithmetic(self, device, dtype, shape):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            check(self, xpu + xpu, cpu + cpu)
            check(self, xpu * xpu, cpu * cpu)
            check(self, xpu[:1] * xpu, cpu[:1] * cpu)
            if dtype != torch.bool:
                check(self, xpu - xpu * 3, cpu - cpu * 3)
                check(self, -xpu, -cpu)
                check(self, xpu.sgn(), cpu.sgn())
                check(self, xpu.abs(), cpu.abs())

    @dtypes(*FLOATS, *COMPLEX)
    def test_div(self, device, dtype):
        cpu = make_data((64, 33), dtype)
        check(self, cpu.to(device) / 7, cpu / 7)
        check(self, cpu.to(device) / (cpu.to(device).abs() + 1), cpu / (cpu.abs() + 1))

    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_compare(self, device, dtype, shape):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            check(self, xpu.eq(xpu), cpu.eq(cpu))
            check(self, xpu.ne(0), cpu.ne(0))
            check(self, xpu.isnan(), cpu.isnan())
            if not dtype.is_complex:
                check(self, xpu.gt(1), cpu.gt(1))
                check(self, xpu.lt(1), cpu.lt(1))

    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_mask(self, device, dtype, shape):
        mask = torch.rand(shape) > 0.4
        data = layouts(make_data(shape, dtype), device)
        for (cpu, xpu), (m, mx) in zip(data, layouts(mask, device), strict=True):
            check(self, xpu.masked_select(mx), cpu.masked_select(m))
            check(self, xpu[mx], cpu[m])
            check(self, xpu.nonzero(), cpu.nonzero())
            check(self, xpu.clone().masked_fill_(mx, 1), cpu.clone().masked_fill_(m, 1))
            value = torch.tensor(1, dtype=dtype)
            check(self, xpu.clone().masked_fill_(mx[:1], value.to(device)), cpu.clone().masked_fill_(m[:1], value))

    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_cat(self, device, dtype, shape):
        for cpu, xpu in layouts(make_data(shape, dtype), device):
            check(self, torch.cat([xpu, xpu[:1], xpu]), torch.cat([cpu, cpu[:1], cpu]))

    @dtypes(*[d for d in DTYPES if d != torch.bool])
    def test_index_add(self, device, dtype):
        # Local memory of kernels is limited, this is the largest index for complex128
        for shape in ((1,), (7,), (16,), (16, 33)):
            cpu = make_data(shape, dtype)
            index = torch.randint(0, 3, shape[:1])
            base = torch.zeros((3, *shape[1:]), dtype=dtype)
            actual = base.to(device).index_add(0, index.to(device), cpu.to(device))
            check(self, actual, base.index_add(0, index, cpu))

    @dtypes(*FLOATS)
    def test_float(self, device, dtype):
        cpu = make_data((64, 33), dtype) / 7
        check(self, cpu.to(device).ceil(), cpu.ceil())
        values = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.0], dtype=dtype)
        check(self, values.to(device).isfinite(), values.isfinite())
        check(self, values.to(device).isnan(), values.isnan())

    @dtypes(torch.float32, torch.float64)
    def test_math(self, device, dtype):
        # Float variants of these are functions of libm, which is not available in kernels
        cpu = make_data((64, 33), dtype).abs() / 7 + 0.1
        xpu = cpu.to(device)
        for name in ("erf", "erfc", "expm1", "lgamma", "log1p", "exp", "log", "sin", "cos", "tan", "sqrt"):
            check(self, getattr(xpu, name)(), getattr(cpu, name)(), rtol=1e-4, atol=1e-5)
            foreach = getattr(torch, f"_foreach_{name}")
            check(self, foreach([xpu, xpu[1:]])[1], getattr(cpu[1:], name)(), rtol=1e-4, atol=1e-5)
        for name in ("hypot", "nextafter", "pow", "atan2", "fmod", "floor_divide", "logaddexp"):
            op = getattr(torch, name)
            check(self, op(xpu, xpu.flip(0)), op(cpu, cpu.flip(0)), rtol=1e-4, atol=1e-5)

    @dtypes(*FLOATS)
    def test_embedding_renorm(self, device, dtype):
        cpu = make_data((9, 33), dtype) + 1
        # Duplicates in different rows of 2D indices are not removed, see "Known limitations"
        index = torch.tensor([1, 3, 1, 7])
        for norm in (1, 2, 3):
            weight = cpu.abs().to(device, copy=True)
            torch.embedding_renorm_(weight, index.to(device), 2, norm)
            expected = torch.embedding_renorm_(cpu.abs().double(), index, 2, norm)
            # CPU and XPU add different epsilons to the norm
            tolerance = 2e-2 if dtype in REDUCED else 1e-5
            check(self, weight, expected.to(dtype), rtol=tolerance, atol=tolerance)

    @dtypes(torch.float32)
    def test_foreach_empty(self, device, dtype):
        empty = torch.empty(0, device=device, dtype=dtype)
        self.assertEqual([t.shape for t in torch._foreach_add([empty, empty], 1)], [empty.shape] * 2)

    @dtypes(*INTS, torch.bool)
    def test_bitwise(self, device, dtype):
        cpu, other = make_data((64, 33), dtype), make_data((64, 33), dtype)
        check(self, cpu.to(device) & other.to(device), cpu & other)

    @dtypes(*COMPLEX)
    def test_view_as_real(self, device, dtype):
        cpu = make_data((64, 33), dtype)
        check(self, torch.view_as_real(cpu.to(device)), torch.view_as_real(cpu))

    @dtypes(*DTYPES)
    def test_cast(self, device, dtype):
        cpu = torch.tensor([3.0, 2.0, 0.5, 0.0])
        check(self, cpu.to(device).to(dtype), cpu.to(dtype))
        check(self, cpu.to(dtype).to(device).to(torch.complex128), cpu.to(dtype).to(torch.complex128))


instantiate_device_type_tests(TestOperators, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
