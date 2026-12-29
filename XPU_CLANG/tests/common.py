import torch


REDUCED = (torch.half, torch.bfloat16)
FLOATS = (torch.float32, torch.float64, *REDUCED)
INTS = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
COMPLEX = (torch.complex64, torch.complex128)
DTYPES = (*FLOATS, *INTS, torch.bool, *COMPLEX)

# (rtol, atol) for comparison with CPU, 0 for other types
TOLERANCE = {
    torch.half: (2e-3, 1e-2),
    torch.bfloat16: (2e-2, 1e-1),
    torch.float32: (1e-5, 1e-4),
    torch.complex64: (1e-5, 1e-4),
    torch.float64: (1e-12, 1e-10),
    torch.complex128: (1e-12, 1e-10),
}


def make_data(shape, dtype):
    """Small integers in the given type, so that most of the results are exact."""
    if dtype == torch.bool:
        return torch.randint(0, 2, shape).bool()
    low = 0 if dtype == torch.uint8 else -9
    if dtype.is_complex:
        real = torch.randint(low, 9, shape, dtype=torch.float64)
        return torch.complex(real, torch.randint(low, 9, shape, dtype=torch.float64)).to(dtype)
    return torch.randint(low, 9, shape).to(dtype)


def layouts(cpu, device):
    """Yields pairs of the same CPU and device tensors in different memory layouts."""
    xpu = cpu.to(device)
    yield cpu, xpu
    if cpu.dim() > 1 and cpu.numel() > 0:
        yield cpu.transpose(0, -1), xpu.transpose(0, -1)
        yield cpu[:, ::3], xpu[:, ::3]


def check(test, actual, expected, rtol=None, atol=None):
    # Compare on CPU: assertEqual on device needs operators which are not enabled
    test.assertEqual(actual.device.type, "xpu")
    if rtol is None:
        rtol, atol = TOLERANCE.get(expected.dtype, (0, 0))
    test.assertEqual(actual.cpu(), expected, rtol=rtol, atol=atol)
