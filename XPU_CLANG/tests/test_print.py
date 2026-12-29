import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import run_tests, TestCase

from common import DTYPES


NAN, INF = float("nan"), float("inf")


class TestPrint(TestCase):
    def check_repr(self, xpu, cpu):
        # Device name moves line breaks, so ignore whitespaces
        text = "".join(repr(xpu).split())
        self.assertIn("device='xpu:0'", text)
        self.assertEqual(text.replace(",device='xpu:0'", ""), "".join(repr(cpu).split()))

    @dtypes(*DTYPES)
    def test_dtype(self, device, dtype):
        for cpu in (
            torch.tensor(2.0),
            torch.empty(0),
            torch.zeros(3),
            torch.tensor([1.5, 0.0, 3.0]),
            torch.arange(24).reshape(2, 3, 4),
            torch.arange(3000).reshape(3, 1000),
            torch.arange(5000),
        ):
            cpu = cpu.to(dtype)
            self.check_repr(cpu.to(device), cpu)

    @dtypes(*DTYPES)
    def test_views(self, device, dtype):
        cpu = torch.arange(40).reshape(4, 10).to(dtype)
        xpu = cpu.to(device)
        self.check_repr(xpu.t(), cpu.t())
        self.check_repr(xpu[:, ::3], cpu[:, ::3])

    def test_values(self, device):
        for cpu in (
            torch.tensor([NAN, INF, -INF, 1.0]),
            torch.tensor([NAN]),
            torch.tensor([1e-9, 1e9, -3.0]),
            torch.tensor([-0.0, 0.0]),
            torch.tensor([1.123456789, -2.5]),
            torch.tensor([1 + 2j, 3 - 4.5j]),
            torch.randn(7, 9),
            torch.randn(3, 4, 5, dtype=torch.float64),
        ):
            self.check_repr(cpu.to(device), cpu)

    def test_lazy_conj_and_neg(self, device):
        cpu = torch.tensor([1 + 2j, 3 - 4j])
        self.check_repr(cpu.to(device).conj(), cpu.conj())
        self.check_repr(cpu.to(device).conj().imag, cpu.conj().imag)

    def test_requires_grad(self, device):
        self.assertIn("requires_grad=True", repr(torch.tensor([1.0, 2.0], device=device, requires_grad=True)))

    def test_format(self, device):
        self.assertEqual(f"{torch.tensor(1.25, device=device):.2f}", "1.25")


instantiate_device_type_tests(TestPrint, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
