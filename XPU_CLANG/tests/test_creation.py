import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check, DTYPES, make_data


SHAPES = ((), (0,), (1,), (1023,), (3, 0), (5, 1000, 3), (2, 3, 4, 5), (3000001,))


def value_for(dtype):
    return True if dtype == torch.bool else 1 - 2j if dtype.is_complex else 3


class TestCreation(TestCase):
    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_create(self, device, dtype, shape):
        value = value_for(dtype)
        check(self, torch.ones(shape, dtype=dtype, device=device), torch.ones(shape, dtype=dtype))
        check(self, torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype))
        expected = torch.full(shape, value, dtype=dtype)
        check(self, torch.full(shape, value, dtype=dtype, device=device), expected)

    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_create_like(self, device, dtype, shape):
        value = value_for(dtype)
        cpu = make_data(shape, dtype)
        xpu = cpu.to(device)
        check(self, torch.ones_like(xpu), torch.ones_like(cpu))
        check(self, torch.zeros_like(xpu), torch.zeros_like(cpu))
        check(self, torch.full_like(xpu, value), torch.full_like(cpu, value))
        check(self, xpu.new_ones(3), cpu.new_ones(3))

    @dtypes(*DTYPES)
    @parametrize("shape", SHAPES)
    def test_fill(self, device, dtype, shape):
        value = value_for(dtype)
        xpu = make_data(shape, dtype).to(device)
        expected = torch.full(shape, value, dtype=dtype)
        check(self, xpu.clone().fill_(value), expected)
        check(self, xpu.clone().fill_(torch.tensor(value, dtype=dtype, device=device)), expected)
        check(self, xpu.zero_(), torch.zeros(shape, dtype=dtype))

    @dtypes(*DTYPES)
    def test_fill_strided(self, device, dtype):
        def fill(t):
            t[:, ::2] = 1
            t.transpose(0, 1)[1:3].zero_()
            t[-1] = 1
            return t

        for shape in ((64, 33), (5, 1000, 3)):
            cpu = make_data(shape, dtype)
            check(self, fill(cpu.to(device)), fill(cpu))


instantiate_device_type_tests(TestCreation, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
