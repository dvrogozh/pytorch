import math

import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check, FLOATS, INTS


N = 1 << 20

# name: (fill function, mean, standard deviation)
DISTRIBUTIONS = {
    "uniform": (lambda t: t.uniform_(-1, 3), 1, 4 / math.sqrt(12)),
    "normal": (lambda t: t.normal_(2, 3), 2, 3),
    "exponential": (lambda t: t.exponential_(0.5), 2, 2),
    "log_normal": (lambda t: t.log_normal_(0, 0.5), math.exp(1 / 8), math.sqrt(math.exp(1 / 2) - math.exp(1 / 4))),
    "geometric": (lambda t: t.geometric_(0.25), 4, math.sqrt(12)),
    "bernoulli": (lambda t: t.bernoulli_(0.3), 0.3, math.sqrt(0.21)),
}


class TestRandom(TestCase):
    def check_moments(self, actual, mean, std):
        # 6 standard errors: does not fail by chance, seeds are fixed as well
        data = actual.cpu().double()
        self.assertEqual(data.mean().item(), mean, rtol=0, atol=6 * std / math.sqrt(data.numel()) + 0.01 * std)
        self.assertEqual(data.std().item(), std, rtol=0.03, atol=0)

    @dtypes(*FLOATS)
    @parametrize("name", list(DISTRIBUTIONS))
    def test_distribution(self, device, dtype, name):
        fill, mean, std = DISTRIBUTIONS[name]
        torch.manual_seed(1)
        first = fill(torch.empty(N, device=device, dtype=dtype))
        second = fill(torch.empty(N, device=device, dtype=dtype))
        self.check_moments(first, mean, std)
        self.assertFalse(torch.equal(first.cpu(), second.cpu()))
        torch.manual_seed(1)
        check(self, fill(torch.empty(N, device=device, dtype=dtype)), first.cpu(), rtol=0, atol=0)

    @dtypes(torch.float32, torch.float64)
    def test_independent(self, device, dtype):
        # Wrong counters of the generator show up as repeated values or as correlation of neighbours
        data = torch.rand(N, device=device, dtype=dtype).cpu().double()
        self.assertGreater(data.unique().numel(), 0.9 * N)
        data = data - data.mean()
        for lag in (1, 2, 4, 16, 1024):
            correlation = (data[lag:] * data[:-lag]).mean() / data.var()
            self.assertLess(correlation.abs().item(), 6 / math.sqrt(N))

    @dtypes(*INTS)
    def test_random(self, device, dtype):
        data = torch.randint(3, 13, (N,), device=device, dtype=dtype).cpu()
        counts = data.long().bincount(minlength=13)
        self.assertEqual(counts[:3].sum().item(), 0)
        self.assertEqual(counts.numel(), 13)
        self.assertEqual(counts[3:], torch.full((10,), N // 10), rtol=0.03, atol=0)

    @dtypes(torch.int32, torch.int64, torch.float32)
    def test_randperm(self, device, dtype):
        for n in (0, 1, 2, 100, 30001, N):
            data = torch.randperm(n, device=device, dtype=dtype).cpu()
            self.assertEqual(data.sort().values, torch.arange(n, dtype=dtype))
        self.assertNotEqual(data, torch.arange(n, dtype=dtype))

    @dtypes(torch.float32)
    def test_generator(self, device, dtype):
        generator = torch.Generator(device).manual_seed(5)
        state = generator.get_state()
        first = torch.randn(1000, device=device, generator=generator)
        generator.set_state(state)
        self.assertEqual(torch.randn(1000, device=device, generator=generator).cpu(), first.cpu())

    @dtypes(torch.float32, torch.float64)
    def test_dropout(self, device, dtype):
        data = torch.nn.functional.dropout(torch.ones(N, device=device, dtype=dtype), 0.25).cpu()
        self.assertEqual(data.unique(), torch.tensor([0, 1 / 0.75], dtype=dtype))
        self.assertEqual((data == 0).double().mean().item(), 0.25, rtol=0.02, atol=0)

    @dtypes(torch.float32, torch.float64)
    def test_multinomial(self, device, dtype):
        weights = torch.tensor([1, 0, 3, 6], device=device, dtype=dtype)
        counts = torch.multinomial(weights, N, replacement=True).cpu().bincount(minlength=4)
        self.assertEqual(counts / N, torch.tensor([0.1, 0, 0.3, 0.6]), rtol=0.03, atol=0)
        for _ in range(20):
            self.assertEqual(torch.multinomial(weights, 3).cpu().sort().values, torch.tensor([0, 2, 3]))


instantiate_device_type_tests(TestRandom, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
