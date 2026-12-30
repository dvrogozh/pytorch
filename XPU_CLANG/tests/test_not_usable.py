import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from common import check


QUANTIZE = {
    "per_tensor": lambda t: torch.quantize_per_tensor(t, 0.1, 0, torch.qint8),
    "per_tensor_qparams": lambda t: torch.quantize_per_tensor(
        t, torch.tensor(0.1, device=t.device), torch.tensor(0, device=t.device), torch.qint8
    ),
    "per_tensor_dynamic": lambda t: torch.quantize_per_tensor_dynamic(t, torch.qint8, False),
    "per_channel": lambda t: torch.quantize_per_channel(
        t, torch.full((4,), 0.1, device=t.device), torch.zeros(4, dtype=torch.int64, device=t.device), 0, torch.qint8
    ),
}


def efficient_attention_backward(t):
    q, seed = t.view(1, 1, 4, 4), torch.tensor(0)
    empty = torch.empty(0, device=t.device)
    return torch.ops.aten._scaled_dot_product_efficient_attention_backward(
        q, q, q, q, empty, q, empty, seed, seed, 0.0, [True, True, True, False]
    )


# Operators of the allowlist which depend on disabled backends or operators
NOT_USABLE = {
    "to_sparse": lambda t: t.to_sparse(),
    "to_sparse_dim": lambda t: t.to_sparse(1),
    "to_sparse_csr": lambda t: t.to_sparse_csr(),
    "to_sparse_csc": lambda t: t.to_sparse_csc(),
    "to_sparse_bsr": lambda t: t.to_sparse_bsr((2, 2)),
    "to_sparse_bsc": lambda t: t.to_sparse_bsc((2, 2)),
    "nested_from_mask": lambda t: torch._nested_tensor_from_mask(t.view(2, 2, 4), t.view(2, 2, 4)[..., 0] == 1),
    "nested_view": lambda t: torch._nested_view_from_buffer(
        t.view(-1), torch.tensor([[2, 4], [2, 4]]), torch.tensor([[4, 1], [4, 1]]), torch.tensor([0, 8])
    ).unbind(),
    "efficient_attention": lambda t: torch.ops.aten._scaled_dot_product_efficient_attention(
        *[t.view(1, 1, 4, 4)] * 3, None, False
    ),
    "efficient_attention_backward": efficient_attention_backward,
    **{f"quantize_{name}": lambda t, f=f: f(t).dequantize() for name, f in QUANTIZE.items()},
}


class TestNotUsable(TestCase):
    """A failure means that an operator works now: update numbers of operators in the documents."""

    @parametrize("name", list(NOT_USABLE))
    def test_not_usable(self, device, name):
        with self.assertRaisesRegex(NotImplementedError, "Could not run|not currently implemented"):
            NOT_USABLE[name](torch.eye(4, device=device))

    def test_fake_quantize(self, device):
        # Does not create quantized tensors, so works
        cpu = torch.linspace(-1, 1, 16)
        expected = torch.fake_quantize_per_tensor_affine(cpu, 0.1, 0, -128, 127)
        check(self, torch.fake_quantize_per_tensor_affine(cpu.to(device), 0.1, 0, -128, 127), expected)


instantiate_device_type_tests(TestNotUsable, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
