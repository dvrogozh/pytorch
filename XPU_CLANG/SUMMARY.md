# PyTorch XPU with upstream LLVM clang: summary

Status as of 2026-12-29. This is a source for a presentation: each section is one or a few slides, and lines which start with *Chart* say how to show a table. How to build and all details are in [XPU_CLANG.md](../XPU_CLANG.md), the history of the work is in [HANDOFF.md](HANDOFF.md).

# Key messages

* PyTorch XPU backend builds and runs with upstream LLVM clang and libsycl, without the Intel DPC++ compiler and **without local patches in LLVM**.
* **682 of 782** XPU operators (87%) run on GPU. The main gaps are matrix multiplication, convolution, softmax and normalization, so real models such as transformers and CNNs do not run yet.
* **29267 official PyTorch tests pass**, 71% of about 41000 which can run on XPU. 86% were executed, 5586 fail, no crashes or hangs. Flash attention is not included. Almost all of the failures come from known missing features, 7 from differences in accuracy.
* It works due to an **800-line compatibility header** which fills gaps of libsycl. The goal is to shrink it to zero as libsycl matures.
* The biggest single blocker is oneDNN, the biggest gaps in libsycl are group functions, `local_accessor` and math functions.

*Chart*: three large numbers: 682 / 782 operators on GPU, 29267 / 40971 tests pass, 0 LLVM patches.

# 1. Engineering details

| Component | Version |
|---|---|
| LLVM (clang, libsycl, liboffload) | `main` at `fef0f6b1288c`, 2026-12-28, no local patches |
| PyTorch | `release/2.14` at `8e712d00397`, branch `clang-2.14` of [dvrogozh/pytorch](https://github.com/dvrogozh/pytorch) |
| torch-xpu-ops | `9022a8338`, the pin of PyTorch 2.14, branch `clang-2.14` of [dvrogozh/torch-xpu-ops](https://github.com/dvrogozh/torch-xpu-ops) |
| GPU | Intel Data Center GPU Max 1550 (4 devices visible) |
| GPU driver | 25.18.33578.95, IGC 2.11.54 |
| Level Zero loader | 1.24.0 |
| CPU | Intel Xeon Gold 6342, 96 threads |
| OS | Ubuntu 24.04, kernel 6.8 |
| Host compiler, Python | gcc 13.3, Python 3.12 |
| Build | Debug, JIT only (no ahead-of-time compilation) |

How it is built:

```
kernel.cpp --(clang++ -fsycl -fno-gpu-rdc)--> object file with SPIR-V --(g++)--> library --(GPU driver, at runtime)--> GPU code
```

* Device code is linked for each source file on its own, there is no separate device link step.
* Each kernel has its own device image, 24274 in total. The first use of a kernel takes about 0.1 seconds instead of 7 (`abs`, Release build).

Size of the changes against the releases:

| Repository | Files | Lines added | Lines removed | Comment |
|---|---|---|---|---|
| PyTorch | 25 | 1760 | 42 | Of these, the overlay header has 800 lines and the operator allowlist 718. Own tests, tools and documents in `XPU_CLANG` are not counted |
| torch-xpu-ops | 19 | 155 | 85 | Includes 3 cherry-picks from upstream |

# 2. Focus of the work

**Goal**: get the eager mode of PyTorch running with upstream clang, find what is missing in LLVM, and keep the cost of rebases low.

Steps:

1. Print a tensor.
2. Creation of tensors, reductions, simple autograd: 41 operators together with step 1.
3. All operators which can be built, 682 on GPU, and the official PyTorch test suite.

Principles:

* Gaps of libsycl are filled in one overlay header instead of changes all over the code.
* Operators are selected by an allowlist, `native_functions.yaml` is not modified.
* What is missing is guarded and throws a clear error, or falls back to a slower but correct way.

Disabled PyTorch features:

| Feature | Reason |
|---|---|
| oneDNN: matrix multiplication, convolution, most of attention | Not tried with upstream clang |
| oneMKL: FFT, dense linear algebra, `dot` | Needs oneAPI. These operators run on CPU |
| SYCL-TLA: flash attention | Needs DPC++ |
| Kineto: profiler | Needs oneAPI |
| Sparse, nested and quantized tensors | Out of scope for now |
| XPUGraph (graph capture) | No `sycl_ext_oneapi_graph` |
| Expandable segments, IPC, peer-to-peer access | No extensions for virtual memory, IPC, peer access |
| Stream priorities | No `sycl_ext_oneapi_queue_priority` |
| Kernels compiled by `torch.compile` (Inductor) | Triton is not installed and was not tried, the static launcher is guarded out |
| Ahead-of-time compilation | libsycl loads only SPIR-V images, and device names of clang do not match `ocloc`, see issue 13 |

# 3. What went well: libsycl features used by PyTorch

These work as they are, without the overlay header:

| Area | Features | LLVM PRs |
|---|---|---|
| Devices | `platform`, `device`, `context`, default context extension (`khr_get_default_context`), most of the device info queries | [#216863](https://github.com/llvm/llvm-project/pull/216863), [#244699](https://github.com/llvm/llvm-project/pull/244699) |
| Queues | In-order queues, queues with a context, `property_list`, `wait` | [#221763](https://github.com/llvm/llvm-project/pull/221763), [#232668](https://github.com/llvm/llvm-project/pull/232668) |
| Kernel launch | `queue::submit`, `handler`, `parallel_for` with `range` and `nd_range`, kernels as function objects | [#216754](https://github.com/llvm/llvm-project/pull/216754) |
| In kernels | `item`, `nd_item`, `group`, `sub_group`, `group_barrier` | [#218971](https://github.com/llvm/llvm-project/pull/218971) |
| Memory | USM: device, host and aligned allocations, `free`, `memcpy`, `memset`, `copy` | [#213468](https://github.com/llvm/llvm-project/pull/213468), [#217933](https://github.com/llvm/llvm-project/pull/217933), [#234983](https://github.com/llvm/llvm-project/pull/234983) |
| Events, errors | `event::wait`, exceptions, `async_handler` | |
| Compiler | `-fno-gpu-rdc`, separate image for each kernel, arithmetic with `double` and `_Float16` | [#218089](https://github.com/llvm/llvm-project/pull/218089) |

* LLVM moves fast: 10 PRs which this work requires were merged from August to November 2026.
* All 24274 device images were compiled by the GPU driver. 565 of them (2.3%) can't be loaded because of complex math functions.
* 136 of the last 149 kernel files compiled either as is (103) or after small additions to the overlay header (33).

*Chart*: timeline of the PRs by merge date, see [Appendix A](../XPU_CLANG.md#appendix-a-key-llvm-prs) for dates. Pie or bar for the kernel files: 103 / 33 / 13.

# 4. What is missing in libsycl

## Core SYCL 2020

| Feature | Used in PyTorch for | Now |
|---|---|---|
| `local_accessor`, `multi_ptr` | Reductions, sorting, scans, normalization | Overlay, limited to 64 KB for a kernel. LLVM [#245670](https://github.com/llvm/llvm-project/pull/245670) is open |
| 3D `local_accessor` | Softmax, layer normalization | Missing |
| `atomic_ref` | Reductions and operators which accumulate values by index | Overlay |
| Math functions (`sycl::exp`, `pow` and about 40 others), `native::` functions | Almost all kernels | Overlay, with OpenCL builtins. `native::recip` is missing |
| `half` | Half precision | Overlay. LLVM [#238751](https://github.com/llvm/llvm-project/pull/238751) was merged and reverted |
| `shift_group_left/right`, `reduce_over_group` | Reductions | Overlay, partially: sum over a sub-group only |
| `group_broadcast`, `select_from_group`, `permute_group_by_xor`, `maximum` | Softmax, normalization | Missing |
| `[[sycl::reqd_sub_group_size]]` | Sorting, normalization | Ignored by clang |
| `get_pointer_type`, `get_pointer_device` | DLPack, copy-on-write tensors | Missing, throws |
| `kernel_bundle`, kernel queries | Work-group size of a kernel | Missing, device limits are used |
| Profiling of events | Timing of events | API is there, but the device reports no support |
| Some device info: sub-group sizes, cache, local memory type | Selection of work-group sizes | Overlay, constants |
| Status of an event | `Event.query()` | Overlay, waits for the event |
| `assert` in kernels | Checks of indices | Ignored |

`buffer`, `accessor`, `vec`, `marray`, `stream`, `reduction` and specialization constants are missing in libsycl too, but the enabled part of PyTorch does not need them.

## DPC++ extensions

| Extension | Used in PyTorch for | Now |
|---|---|---|
| `enqueue_barrier`, `queue_empty` | Events, streams, caching allocator | Replaced with a wait on host: correct, but slower |
| Free function kernels, `work_group_scratch_memory` | `repeat_interleave`, and more kernels in `main` of torch-xpu-ops | Missing. **Risk for the next rebase** |
| `intel_device_info` | Free memory, number of EUs, UUID | Default values, query of free memory throws |
| `device_architecture` | Selection of algorithms | Missing |
| `bfloat16` class | int4 matrix multiplication | Missing |
| `graph` | XPUGraph | Missing |
| `virtual_mem`, `inter_process_communication`, `peer_access` | Allocator features, multi-process and multi-device | Missing |
| `queue_priority`, `profiling_tag` | Stream priorities, timing | Missing |
| Level Zero interoperability | Inductor | Not fully implemented in libsycl |

*Chart*: one table with a color for each row: green for overlay, yellow for a slower fallback, red for missing.

# 5. What went bad: issues in other components

| # | Component | Issue | Reason | Status |
|---|---|---|---|---|
| 1 | LLVM and GPU driver | Kernels fail to link: `undefined reference to __spirv_IAddCarry` | LLVM turns checks such as `a + b < a`, `i > 0` next to `i - 1`, and some simple loops into `OpIAddCarry`, which the GPU driver does not support. Unsigned overflow builtins fail for the same reason. By the code, newer drivers support it (IGC 2.39 and 2.43), not tried | Workarounds in 5 files, LLVM issue is not filed. Possible fix in LLVM, not tested: do not form the instruction for SPIR-V (`shouldFormOverflowOp`), does not help the builtins |
| 2 | LLVM | Float functions such as `expf` are not found on device | clang keeps calls of libm because they set `errno`, and there is no libm for the device | Fixed with `-fno-math-errno` and 7 functions in the overlay header |
| 3 | LLVM | Complex `exp`, `pow`, `sqrt` and others are not found on device | The same, but there are no builtins for complex types | **Open**, 465 tests fail |
| 4 | LLVM | Float32 division is not correctly rounded | clang has no option for precise division as DPC++ does | Open, small differences from CPU |
| 5 | LLVM | First use of a kernel took minutes | All kernels of a source file are in one device image by default | Fixed with an option |
| 6 | libsycl | Crash on a kernel with an empty range | Assert in liboffload, DPC++ ignores such kernels | Workaround |
| 7 | liboffload | USM pointers captured by kernels did not work | Regression in [#224930](https://github.com/llvm/llvm-project/pull/224930) | Fixed upstream in [#229384](https://github.com/llvm/llvm-project/pull/229384) |
| 8 | GPU driver | Crash while compiling `min` and `max` kernels | Kernels compiled with `-O0` | Workaround: `-O2` for device code in Debug build |
| 9 | torch-xpu-ops | `index_reduce` gives wrong results for more than 16 indices | Values are summed in local memory for all types of reduction | Operator is disabled. `main` has the same bug |
| 10 | torch-xpu-ops | `embedding_renorm_` did nothing | Local memory was never allocated | Fixed, `main` has other code |
| 11 | torch-xpu-ops | `embedding_renorm_` may scale a row twice | Duplicates in 2D indices are not removed | **Open**. `main` has the same bug |
| 12 | PyTorch | Debug build failed | Conflicting declaration of `__assert_fail` | Fixed |
| 13 | LLVM | Ahead-of-time compilation does not work | clang passes `xe-pvc` to `ocloc`, which knows only `pvc` in the tested version. Besides that, libsycl rejects images other than SPIR-V | **Open** |

Issues 9, 10 and 11 were found with clang, but the reason is in the source code. They were not checked with DPC++.

*Chart*: number of issues by component:

| Component | Fixed or worked around | Open |
|---|---|---|
| LLVM: clang, libsycl, liboffload | 5 | 3 |
| GPU driver | 1 | 0 |
| torch-xpu-ops | 2 | 1 |
| PyTorch | 1 | 0 |

Issue 1 is counted for LLVM, disabling of an operator is counted as a workaround.

# 6. Operators

782 operators have an implementation for the `XPU` dispatch key in `native_functions.yaml`. Implementations for sparse, nested and quantized tensors on XPU (`SparseXPU`, `NestedTensorXPU`, `QuantizedXPU` and similar keys) are not counted, all of them are disabled.

| | Operators | Share |
|---|---|---|
| Run on GPU | 682 | 87% |
| Registered, but run on CPU: need oneMKL | 16 | 2% |
| Registered, but not usable: depend on what is disabled | 15 | 2% |
| Not enabled | 69 | 9% |

*Chart*: donut of the table above: green, yellow, orange, red. Only the first group is counted as running on GPU in this document.

*Chart*: progress of operators on GPU: 41 after step 2, 682 after step 3.

## By area

*Chart*: stacked horizontal bars: green for GPU, yellow for CPU, orange for not usable, red for not enabled.

| Area | On GPU | CPU fallback | Not usable | Not enabled |
|---|---|---|---|---|
| Foreach and fused optimizers | 153 | 0 | 0 | 0 |
| Math, comparison, bitwise | 121 | 0 | 0 | 0 |
| Pooling, resize and padding | 80 | 0 | 0 | 0 |
| Indexing, creation and copy | 76 | 0 | 0 | 2 |
| Reductions, scans, sorting | 73 | 0 | 0 | 0 |
| Activations | 48 | 0 | 0 | 0 |
| Special functions | 44 | 0 | 0 | 0 |
| Matrix multiplication and attention | 2 | 0 | 2 | 31 |
| Softmax and normalization | 3 | 0 | 0 | 31 |
| Random and dropout | 31 | 0 | 0 | 0 |
| Losses | 30 | 0 | 0 | 0 |
| FFT and linear algebra | 5 | 16 | 0 | 0 |
| Sparse and nested tensors | 1 | 0 | 9 | 5 |
| Quantization | 11 | 0 | 4 | 0 |
| Recurrent networks | 4 | 0 | 0 | 0 |
| **Total** | **682** | **16** | **15** | **69** |

## Why 100 operators do not run on GPU

*Chart*: donut or bars, a color for each reason.

| Reason | Operators |
|---|---|
| Matrix multiplication and attention: need oneDNN | 29 |
| Batch normalization: missing group functions | 18 |
| FFT (6), dense linear algebra (8), `dot` and `vdot`: need oneMKL, run on CPU | 16 |
| Softmax: 3D `local_accessor`, group functions | 7 |
| Sparse and nested tensors: out of scope | 14 |
| Layer and RMS normalization: 3D `local_accessor`, group functions | 4 |
| Quantized tensors: out of scope, a tensor can be created, but not read | 4 |
| Flash attention: needs SYCL-TLA and DPC++ | 2 |
| int4 matrix multiplication: `bfloat16` class | 2 |
| Weight normalization: does not compile, not investigated | 2 |
| `repeat_interleave`: free function kernels | 1 |
| `index_reduce`: bug in torch-xpu-ops | 1 |
| **Total** | **100** |

Mind when reading these numbers:

* Not usable are `_to_sparse` and its variants (6), nested tensor helpers (3), `quantize_per_tensor` and `quantize_per_channel` (4), and memory efficient attention (2), which calls `bmm`. These were found by calling operators which have no complete kernel of their own.
* On GPU means that the operator is registered and its kernels compile. Not each of them was confirmed by a test.
* Operators count with their variants, for example `sum.out`. Areas were assigned by names.
* Operators which run on CPU copy data there and back. They were found in the sources and confirmed by profiles of calls. `mode` has kernels, but uses CPU for some inputs, as it does with DPC++.
* Math operators such as `exp` work for real types only. Complex types fail.
* Convolution is not in these numbers: it is registered by oneDNN in another way.

# 7. What can be tried

Build as described in [XPU_CLANG.md](../XPU_CLANG.md#4-build-pytorch), then run outside of the source folder:

```
python -c 'import torch; print(torch.xpu.get_device_name(), torch.randn(3, device="xpu"))'
python -c 'import torch; t = torch.randn(1000, device="xpu"); print(t.sort()[0][:3], t.topk(3)[0], t.exp().cumsum(0)[-1])'
python -c 'import torch; x = torch.tensor([1.0, 2.0, 3.0], device="xpu", requires_grad=True); (x * x).sum().backward(); print(x.grad)'
```

Training of a small model, a line fitted with Adam. Prints weights close to 3 and 0.5:

```python
import torch

x = torch.linspace(-1, 1, 1000, device="xpu")
y = 3 * x + 0.5 + 0.1 * torch.randn_like(x)
w = torch.zeros(2, device="xpu", requires_grad=True)
optimizer = torch.optim.Adam([w], lr=0.1)
for _ in range(200):
    loss = (w[0] * x + w[1] - y).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
print(w.detach(), loss.item())
```

| Works | Does not work yet |
|---|---|
| Creation, printing, copy, indexing | `a @ b`, `nn.Linear` |
| Math, reductions, `sort`, `topk`, `cumsum` | `nn.Conv2d` |
| Random numbers, dropout | `softmax`, attention |
| Autograd, optimizers | `nn.BatchNorm2d`, `nn.LayerNorm` |
| `interpolate`, pooling, `group_norm`, `gelu`, `embedding`, losses | `exp` and similar of complex tensors |
| | `torch.compile` |

`torch.fft`, `torch.linalg.inv`, `torch.dot` and similar can be called, but run on CPU.

# 8. Tests

## Official PyTorch tests

PyTorch 2.14 has about 41000 tests which can run on XPU. We executed 86% of them, and 71% pass. Tests which are skipped with any build, and flash attention, are not included. Tests of torch-xpu-ops are not counted.

*Chart*: one stacked bar of all tests which can run: 29267 passed (71%), 5586 failed (14%), 304 failed as expected (1%), 5814 not executed (14%).

*Chart*: stacked bars for each group.

| Group | Can run | Executed | Passed | Failed |
|---|---|---|---|---|
| Operators and core (`test/*.py`) | 32710 | 32453 | 28851 | 3307 |
| Inductor | 6716 | 1329 | 68 | 1254 |
| XPU specific (`test/xpu`) | 926 | 920 | 95 | 825 |
| Distributed, including XCCL | 242 | 133 | 62 | 71 |
| `test/nn` | 201 | 189 | 93 | 96 |
| Dynamo | 163 | 121 | 90 | 29 |
| Profiler | 13 | 12 | 8 | 4 |
| **Total** | **40971** | **35157** | **29267** | **5586** |

Executed tests include those which are expected to fail. Not executed tests need components which we do not have: almost all of them Triton, the rest XCCL, SciPy and others.

**Flash attention** is shown separately: about 40300 more tests can run once it is enabled. Almost all of them are combinations of parameters of a single test, `test_flash_attention_vs_math_fused`, and would hide everything else.

Mind when reading these numbers:

* The number of tests which can run is an estimate. Reasons of skipped tests were sorted into missing in our build, or not applicable to XPU: tests only for CPU or CUDA, data types without gradients, tests which are marked in PyTorch as not working on XPU.
* Only tests with XPU or XCCL in the name are counted. Up to 17700 other tests in files which mention XPU may use GPU too, 8200 of them for Inductor and 1300 for distributed.
* Some tests are not counted since their files can't be loaded without packages such as Triton.
* The numbers can be updated with `XPU_CLANG/tools/run_pytorch_tests.py --all`, see [PyTorch test suite](../XPU_CLANG.md#pytorch-test-suite).
* All tests were executed with the Debug build. There were no crashes or hangs, but 39 gradient tests of complex128 needed more than 2 minutes each.

## Main test files

*Chart*: stacked bars for each file, green for passed and red for failed. Skipped tests are too many to show in the same scale.

| File | Passed | Failed | Pass rate | Skipped or expected to fail |
|---|---|---|---|---|
| `test_binary_ufuncs.py` | 12454 | 212 | 98% | 678 |
| `test_reductions.py` | 4430 | 93 | 98% | 226 |
| `test_foreach.py` | 3610 | 42 | 99% | 94 |
| `test_modules.py` | 2402 | 861 | 74% | 427 |
| `test_ops.py` | 2378 | 356 | 87% | 21479 |
| `test_ops_gradients.py` | 1573 | 456 | 78% | 3401 |
| `test_ops_fwd_gradients.py` | 1393 | 410 | 77% | 1413 |
| `test_view_ops.py` | 271 | 6 | 98% | 3 |
| `test_indexing.py` | 142 | 36 | 80% | 13 |
| `test_transformers.py` | 8 | 167 | 5% | 70581 |
| `test_xpu.py` | 82 | 69 | 54% | 14 |
| `test_dlpack.py` | 18 | 99 | 15% | 42 |
| `nn/test_embedding.py` | 82 | 34 | 71% | 30 |
| `test_native_mha.py` | 1 | 52 | 2% | 1 |
| `test_python_dispatch.py` | 18 | 2 | 90% | 0 |
| `test_custom_ops.py` | 13 | 5 | 72% | 13 |
| `test_accelerator.py` | 12 | 3 | 80% | 1 |
| `test_bmm_outer_product.py` | 2 | 8 | 20% | 1 |
| `test_utils.py` | 5 | 1 | 83% | 0 |
| `test_content_store.py` | 4 | 0 | 100% | 0 |
| **Total** | **28898** | **2912** | **91%** | **98417** |

Most of the skipped tests are marked in PyTorch as not working on XPU (20386 tests in `test_ops.py`), or need flash attention (70581 tests in `test_transformers.py`).

At most 563 of the passed tests in these files (2%), selected by name, are for FFT, `dot` and linear algebra. Many of them check code which runs on CPU, not kernels.

## Why tests fail

*Chart*: horizontal bars, a color for each owner.

| Reason | Tests | Owner |
|---|---|---|
| Matrix multiplication, convolution, attention: no oneDNN | 2955 | Build configuration |
| Triton is not installed | 968 | Build configuration |
| Softmax and normalization are not built | 483 | libsycl |
| Complex math functions | 465 | LLVM |
| Some data types of an operator do not work, for reasons of this table (`test_dtypes`) | 160 | Mixed |
| No `get_pointer_type` (DLPack, copy-on-write) | 144 | libsycl |
| `test_xpu_expandable_segments.py`: mostly no virtual memory extension | 80 | libsycl |
| No query of free memory | 69 | libsycl |
| `index_reduce` is disabled | 68 | torch-xpu-ops |
| No XCCL | 61 | Build configuration |
| No graph extension | 43 | libsycl |
| Other: environment, `repeat_interleave`, profiling of events | 45 | Mixed |
| Sparse tensors are not enabled | 35 | Out of scope |
| Less accurate results | 7 | LLVM |
| Local memory over 64 KB | 3 | libsycl |
| **Total** | **5586** | |

*Chart*: progress of `sum`, `mean`, `argmax` and `argmin` tests of `test_reductions.py`: 11 of 1244 passed before random generators and `le` were enabled, 1391 of 1521 pass now. Selection of tests is slightly different.

## Other tests

| Tests | Result |
|---|---|
| Own tests, `XPU_CLANG/tests` | 1224 of 1224 pass |
| C++ tests of c10 and ATen for XPU | 32 pass, 4 fail: 3 because of `get_pointer_type`, 1 because of profiling of events |
| Device images compiled with `ocloc` | 24274 compile, 565 of them use complex functions which do not exist |

# 9. Next steps

| Priority | Step | Unblocks |
|---|---|---|
| 1 | Try to build oneDNN with upstream clang | 2955 tests, `Linear`, `Conv2d`, attention: the condition for real models |
| 2 | Group functions and 3D `local_accessor` in the overlay header, then in libsycl | 483 tests, softmax and normalization |
| 3 | Complex math functions on device | 465 tests |
| 4 | Report issues: `OpIAddCarry` to LLVM, `index_reduce` and `embedding_renorm_` to torch-xpu-ops | |
| 5 | Work with LLVM community on `local_accessor` (#245670), `half` (#238751), math functions, `atomic_ref`, group functions, `get_pointer_type` | Shrinks the overlay header |
| 6 | Barriers without a wait on host, profiling of events, query of free memory | Performance and memory management |
| 7 | Free function kernels in LLVM | Rebase on newer torch-xpu-ops |
| 8 | Measure performance against DPC++, build in Release mode | |
| 9 | Ahead-of-time compilation: device names in clang, native images in libsycl | No compilation at the first use of a kernel |
| 10 | Inductor: try Triton with this build | 968 failed and about 5400 not executed tests, `torch.compile` |
| 11 | FFT and linear algebra on GPU: oneMKL or another implementation | 16 operators which run on CPU now |
| 12 | CI which builds PyTorch with LLVM `main` | Finds regressions early |

# 10. Open questions and what was not checked

* **No comparison with DPC++.** The official tests were not run with the DPC++ build on the same system, so it is not known which failures are not related to clang.
* **No performance numbers.** Waits on host and JIT compilation are expected to be slower.
* Only one type of GPU and only Linux were tried. Debug build only since most of the operators were enabled; Release was verified for printing of tensors.
* The 64 KB limit of local memory and the ignored sub-group size may affect other GPUs or larger inputs.
* Multi-device use, XCCL and Inductor with Triton were not tested. Sparse, nested and quantized tensors are disabled.
* Builds with DPC++ from the same branches were not verified.

Risks:

* torch-xpu-ops moves kernels to free functions, which LLVM does not support. PyTorch 2.14 may be the last release where this approach works with few changes.
* clang and libsycl have to be built from the same commit, their interface still changes.
