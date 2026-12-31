# PyTorch XPU with upstream LLVM clang

Goal: build the PyTorch XPU backend with upstream LLVM clang and its SYCL runtime (libsycl) instead of the Intel DPC++ compiler (`icpx`). SYCL support in LLVM is not complete, so PyTorch features which LLVM does not support yet are cut off, and are returned as LLVM matures.

SYCL features which libsycl does not have yet are added by a compatibility header, called overlay header in this document: [c10/xpu/libsycl_compat/sycl/sycl.hpp](c10/xpu/libsycl_compat/sycl/sycl.hpp). See [How unsupported features are cut off](#7-how-unsupported-features-are-cut-off).

A summary of results for presentations is in [XPU_CLANG/SUMMARY.md](XPU_CLANG/SUMMARY.md).

Contents:

1. [Current state](#1-current-state)
2. [Setup](#2-setup): the only section with machine-specific values
3. [Build LLVM](#3-build-llvm)
4. [Build PyTorch](#4-build-pytorch)
5. [Verify](#5-verify)
6. [Extended tests](#6-extended-tests)
7. [How unsupported features are cut off](#7-how-unsupported-features-are-cut-off)
8. [Known limitations](#8-known-limitations)
9. [Next steps](#9-next-steps)
10. [Maintenance](#10-maintenance)
11. [Appendix A. Key LLVM PRs](#appendix-a-key-llvm-prs)

To continue this work, read also [XPU_CLANG/HANDOFF.md](XPU_CLANG/HANDOFF.md): rules, decisions, and what was tried before. Examples of prompts for AI agents are in [XPU_CLANG/prompts](XPU_CLANG/prompts): to [replicate results](XPU_CLANG/prompts/replicate.md) and to [continue the work](XPU_CLANG/prompts/continue.md).

# 1. Current state

Update this section on each rebase or LLVM update.

| Component | Repository | Branch | Based on |
|---|---|---|---|
| PyTorch | https://github.com/dvrogozh/pytorch | `clang-2.14` | `release/2.14` at `8e712d00397` |
| torch-xpu-ops | https://github.com/dvrogozh/torch-xpu-ops | `clang-2.14` | `9022a8338` (pin of PyTorch 2.14) |
| LLVM | https://github.com/llvm/llvm-project | `main` | tested at `fef0f6b1288c`, no local patches |

Both repositories use the same branch name. Commits which are pushed already are not changed, new work is added on top of them, see [XPU_CLANG/HANDOFF.md](XPU_CLANG/HANDOFF.md).

For LLVM changes this work depends on see [Appendix A](#appendix-a-key-llvm-prs).

# 2. Setup

Everything below uses these variables. Set them to match your machine; nothing else in this document depends on the location of the clones.

| Variable | Meaning | Reference setup |
|---|---|---|
| `VENV` | Python virtual environment | `~/pytorch.xpu.clang` |
| `LLVM_SRC` | LLVM clone, needed only to build LLVM | `~/git/llvm-project` |
| `LLVM_INSTALL` | LLVM install prefix | `~/git/llvm-project/_install` |
| `PYTORCH_SRC` | PyTorch clone | `~/git/pytorch/pytorch.clang` |

```
export VENV=$HOME/pytorch.xpu.clang
export LLVM_SRC=$HOME/git/llvm-project
export LLVM_INSTALL=$LLVM_SRC/_install
export PYTORCH_SRC=$HOME/git/pytorch/pytorch.clang
```

Reference system (other versions are likely to work, but were not tried):

* Intel Data Center GPU Max 1550, Ubuntu 24.04
* GPU driver 25.18.33578.95 (`libze-intel-gpu1`), Level Zero loader and headers 1.24.0 (`libze1`, `libze-dev`)
* gcc 13.3 (host compiler of PyTorch), Python 3.12, cmake 4.5.2, ninja 1.13

## Clean shell

Use a newly started shell which does not inherit an environment of another SYCL compiler. Environments of `icpx`, `dpclang` and `clang` are not compatible and must never be mixed:

* do not activate oneAPI (`/opt/intel/oneapi/setvars.sh`)
* do not have other `icpx`, `dpclang` or `clang` in `PATH`

## First time setup

Skip this if the clones and the virtual environment exist already.

```
python3 -m venv $VENV
source $VENV/bin/activate

git clone https://github.com/llvm/llvm-project.git $LLVM_SRC

git clone -b clang-2.14 https://github.com/dvrogozh/pytorch.git $PYTORCH_SRC
cd $PYTORCH_SRC
git submodule update --init --recursive
pip install cmake ninja -r requirements.txt
```

torch-xpu-ops does not need to be cloned manually. PyTorch cmake clones it to `third_party/torch-xpu-ops` from the URL in `caffe2/CMakeLists.txt`, and on each configuration fetches it and checks out the branch set in `third_party/xpu.txt`.

An existing local branch is not fast-forwarded: to get new commits run `git pull` in `third_party/torch-xpu-ops`. This also means that local commits in it are used as is.

## Activate the environment

Run in each new shell after setting the variables above:

```
source $VENV/bin/activate
export PATH=$LLVM_INSTALL/bin:$PATH
export CMAKE_PREFIX_PATH=$LLVM_INSTALL
export LD_LIBRARY_PATH=$LLVM_INSTALL/lib/$($LLVM_INSTALL/bin/clang -print-target-triple):$LLVM_INSTALL/lib:$LD_LIBRARY_PATH
```

Check that the right compiler is used and that a GPU is visible:

```
which clang++   # must be in $LLVM_INSTALL/bin
cat > /tmp/hello.cpp <<'EOT'
#include <sycl/sycl.hpp>
#include <iostream>
int main() {
  sycl::queue q;
  std::cout << q.get_device().get_info<sycl::info::device::name>() << "\n";
}
EOT
clang++ -fsycl /tmp/hello.cpp -o /tmp/hello && /tmp/hello
```

# 3. Build LLVM

Skip this if LLVM is already installed in `$LLVM_INSTALL`. An existing build can be used if it has `clang` and the `libsycl` and `offload` runtimes with the `level_zero` plugin.

A recent cmake is needed, the one from the virtual environment is fine.

```
source $VENV/bin/activate
cd $LLVM_SRC
cmake -G Ninja -S llvm -B _build \
      -DLLVM_ENABLE_PROJECTS="clang" \
      -DLLVM_INSTALL_UTILS=ON \
      -DLLVM_INCLUDE_TESTS=ON \
      -DCMAKE_INSTALL_PREFIX=$LLVM_INSTALL \
      -DLLVM_ENABLE_RUNTIMES="offload;openmp;libsycl" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLVM_ENABLE_ASSERTIONS=ON \
      -DLIBOMPTARGET_PLUGINS_TO_BUILD=level_zero
cmake --build _build
cmake --install _build
```

Then [activate the environment](#activate-the-environment).

# 4. Build PyTorch

```
cd $PYTORCH_SRC
XPU_SYCL_COMPILER=clang DEBUG=1 CMAKE_BUILD_TYPE=Debug \
BUILD_EAGER_MODE=OFF USE_XPU=1 USE_KINETO=0 USE_ONEMKL_XPU=0 USE_MKLDNN=0 USE_SYCLTLA=0 \
  python -m pip install --no-build-isolation -v -e . 2>&1 | tee log.txt
```

For Release build replace `DEBUG=1 CMAKE_BUILD_TYPE=Debug` with `CMAKE_BUILD_TYPE=Release`. Release build was verified with the first operators, but not since most of them were enabled. They share the `build` directory, so switching between them rebuilds almost everything.

* `XPU_SYCL_COMPILER=clang` selects upstream clang
* `BUILD_EAGER_MODE=OFF` builds only the operators in `cmake/xpu_op_allowlist.txt`
* `USE_KINETO=0`, `USE_ONEMKL_XPU=0`, `USE_MKLDNN=0` disable components which need DPC++ or oneAPI
* `USE_SYCLTLA=0` disables SYCL-TLA kernels (flash attention) which need DPC++. Debug build disables them anyway, Release build does not

Remove the `build` directory after switching to a different SYCL compiler.

## How SYCL kernels are built

1. Each source file with kernels is compiled by `clang++ -fsycl -fno-gpu-rdc -c`. Device code is linked and finalized to SPIR-V right there and is embedded in the object file (`.sycl_fatbin` section).
2. Object files are linked by the host compiler (`g++`) as usual. Debug build makes a separate library for each source file with kernels, Release build puts all kernels in `libtorch_xpu.so`.
3. GPU driver compiles SPIR-V on the first use of a kernel (JIT). There is no ahead-of-time compilation.

Each kernel is placed in its own device image (`--module-split-mode=kernel`), so that only the kernels which are really used get compiled. By default there is one image for a source file, and the first use of any kernel compiles hundreds of them, which takes minutes.

Device code is optimized and has no debug info in Debug build as well. Use `XPU_DEVICE_DEBUG=1` or `DEBUG_XPU=1` to change that, see `cmake/BuildFlags.cmake` in torch-xpu-ops. Neither was tried with clang.

`-fgpu-rdc`, the default of clang, does not work with the link by `g++`: kernels are not found at runtime. It requires an additional device link step with `clang++ -fsycl -r`. This would be needed only if kernels call device functions defined in other source files, which torch-xpu-ops does not do.

All combinations were tried with Debug and Release builds:

| Options | Result |
|---|---|
| `-fno-gpu-rdc` | works, used |
| `-fno-gpu-rdc` and `-r` | works, no benefit |
| `-fgpu-rdc` and `-r` | works, no benefit unless kernels call device functions from other source files |
| `-fgpu-rdc` | builds, but fails at runtime with `No registered device image provides kernel` |

The time of the first kernel use is about the same in all working modes.

# 5. Verify

Run from outside of `$PYTORCH_SRC`.

Must work:

```
python -c "import torch"
python -c "import torch; print(torch.xpu.is_available())"
python -c 'import torch; t = torch.tensor([1.0, 2.0, 3.0], device="xpu:0")'
python -c 'import torch; t = torch.tensor([1.0, -2.0, 3.0], device="xpu:0"); print(torch.abs(t).to(torch.int32).cpu())'
python -c 'import torch; t = torch.tensor([1.0, 2.0, 3.0], device="xpu:0"); print(t)'
python -c 'import torch; print(torch.ones(2, 3, device="xpu:0"), torch.zeros(3, device="xpu:0"), torch.full((3,), 2.5, device="xpu:0"))'
python -c 'import torch; t = torch.tensor([[1.0, 5.0], [3.0, 4.0]], device="xpu:0"); print(t.sum(), t.mean(dim=1), t.argmax())'
python -c 'import torch; x = torch.tensor([1.0, 2.0, 3.0], device="xpu:0", requires_grad=True); (x * x).sum().backward(); print(x.grad)'
python -c 'import torch; print(torch.rand(3, device="xpu:0"), torch.randn(3, device="xpu:0"), torch.randperm(5, device="xpu:0"))'
python -c 'import torch; t = torch.randn(1000, device="xpu:0"); print(t.sort()[0][:3], t.topk(3)[0], t.exp().cumsum(0)[-1])'
```

C++ tests:

```
for t in $PYTORCH_SRC/build/bin/c10_xpu_* $PYTORCH_SRC/build/bin/xpu_*; do $t; done
```

Known failures:

| Test | Reason |
|---|---|
| `XPUDeviceTest.PointerGetDevice`, `XpuDeviceTest.getDeviceFromPtr`, `XpuDeviceTest.getGlobalIdxFromDevice` | no `sycl::get_pointer_type` in libsycl |
| `XPUGuardTest.EventBehavior` | libsycl reports that the device does not support profiling of events |

# 6. Extended tests

Tests written for this work are in `XPU_CLANG/tests`, separately from the tests of PyTorch. They compare results on XPU with CPU for different data types, shapes and memory layouts. Run all of them, it takes about 2 minutes on 96 cores:

```
python $PYTORCH_SRC/XPU_CLANG/tests/run.py
```

All tests have to pass. Pass names of files to run only some of them, `-j` to change the number of processes and `-l <folder>` to keep the output. A single file can be run as any test of PyTorch, for example `python test_print.py -v -k '*float32*'`.

| File | Tests |
|---|---|
| `test_creation.py` | `ones`, `zeros`, `full`, their `_like` variants, `fill_` and `zero_` |
| `test_reductions.py` | `sum`, `mean`, `argmax`, `argmin`, `min`, `max` |
| `test_operators.py` | arithmetic, comparison, masks, `cat`, `index_add`, type casts |
| `test_random.py` | random generators: `rand`, `randn`, `randint`, `randperm`, dropout, `multinomial` and others |
| `test_print.py` | `repr` of tensors is the same as on CPU |
| `test_autograd.py` | gradients of simple functions and a small training loop |
| `test_sycl.py` | builds and runs programs from the `sycl` folder, which test the overlay header without PyTorch |
| `test_not_usable.py` | operators of the allowlist which can not work yet, see [Known limitations](#8-known-limitations). A failure means that one of them works now: update the numbers of operators |

These cover basic operators and problems which were found on the way. The rest of the operators is covered by the [PyTorch test suite](#pytorch-test-suite).

## Tools

`XPU_CLANG/tools` has scripts which help to find problems early:

* `check_kernels.py` compiles device code of the built kernels with `ocloc`, so problems of the GPU driver are found without running each kernel. It also reports functions which kernels call but nobody provides. Takes names of kernel source files, or checks everything in about 2 minutes on 96 cores. At the moment 565 of 24274 device images fail, all because of [complex math functions](#8-known-limitations).
* `run_pytorch_tests.py` runs test files of PyTorch in parallel, continues after crashes, groups failures by reason and counts how many of the tests which can run were executed and passed.
* `watch_build.sh` watches a build which runs in background and reports stalls, too long compilation, errors and low memory.

## PyTorch test suite

Use the runner to run test files from `$PYTORCH_SRC/test` for XPU. It stores results of each test in the output folder while it runs, so they are not lost if it is interrupted:

```
python $PYTORCH_SRC/XPU_CLANG/tools/run_pytorch_tests.py -o /tmp/results test_reductions.py test_ops.py
```

Option `-k` selects tests by name. To run everything, which takes more than an hour:

```
python $PYTORCH_SRC/XPU_CLANG/tools/run_pytorch_tests.py -o /tmp/results --all -t 1500
```

This searches all test files for tests with XPU or XCCL in the name: 113 files have them in PyTorch 2.14. Files which can not be loaded, usually because of a missing package, are listed in the output. The long time limit is for 39 gradient tests of complex128, which take from 2 to 20 minutes each.

At the end it prints a summary by folder, use `--summary` to print it again for existing results. Tests which can run are executed tests and those which are skipped only because something is missing, such as Triton or XCCL. Skipped tests are sorted by the text of the reason, see `MISSING` and `NOT_APPLICABLE` in the script: check these after a rebase and when new packages are installed. Tests skipped for flash attention are counted separately. 30240 of these 70581 would be skipped anyway since a causal mask needs the same length of query and key, so about 40300 can run.

To debug a single test run it directly:

```
cd $PYTORCH_SRC/test
PYTORCH_TESTING_DEVICE_ONLY_FOR=xpu python test_reductions.py TestReductionsXPU.test_mean_xpu_float32
```

Results of the Debug build. Most of the skipped tests are marked in PyTorch as not working on XPU, or need flash attention (`test_transformers.py`):

| File | Tests | Passed | Failed | Skipped or expected to fail |
|---|---|---|---|---|
| `nn/test_embedding.py` | 146 | 82 | 34 | 30 |
| `test_accelerator.py` | 16 | 12 | 3 | 1 |
| `test_binary_ufuncs.py` | 13344 | 12454 | 212 | 678 |
| `test_bmm_outer_product.py` | 11 | 2 | 8 | 1 |
| `test_content_store.py` | 4 | 4 | 0 | 0 |
| `test_custom_ops.py` | 31 | 13 | 5 | 13 |
| `test_dlpack.py` | 159 | 18 | 99 | 42 |
| `test_foreach.py` | 3746 | 3610 | 42 | 94 |
| `test_indexing.py` | 191 | 142 | 36 | 13 |
| `test_native_mha.py` | 54 | 1 | 52 | 1 |
| `test_python_dispatch.py` | 20 | 18 | 2 | 0 |
| `test_reductions.py` | 4749 | 4430 | 93 | 226 |
| `test_utils.py` | 6 | 5 | 1 | 0 |
| `test_view_ops.py` | 280 | 271 | 6 | 3 |
| `test_xpu.py` | 165 | 82 | 69 | 14 |
| `test_modules.py` | 3690 | 2402 | 861 | 427 |
| `test_ops.py` | 24213 | 2378 | 356 | 21479 |
| `test_transformers.py` | 70756 | 8 | 167 | 70581 |
| `test_ops_fwd_gradients.py` | 3216 | 1393 | 410 | 1413 |
| `test_ops_gradients.py` | 5430 | 1573 | 456 | 3401 |
| Other 93 files: Inductor, `test/xpu`, distributed, Dynamo, found with `--all` | 10122 | 369 | 2674 | 7079 |
| Total | 140349 | 29267 | 5586 | 105496 |

These are all tests with XPU or XCCL in the name. 40971 of them can run on XPU, not counting flash attention: the rest is skipped with any build. 35157 were executed, 5814 need Triton, XCCL or other missing packages. See [XPU_CLANG/SUMMARY.md](XPU_CLANG/SUMMARY.md) for details.

Reasons of failures:

| Reason | Tests |
|---|---|
| Matrix multiplication, convolution and attention, which need oneDNN | 2955 |
| Triton is not installed | 968 |
| Softmax and normalization are not built | 483 |
| Complex math functions | 465 |
| `test_dtypes`: some data types of an operator do not work for the reasons above | 160 |
| No `sycl::get_pointer_type`, used by DLPack and COW tensors | 144 |
| `test_xpu_expandable_segments.py`: mostly no `sycl_ext_oneapi_virtual_mem` | 80 |
| No query of free memory | 69 |
| `index_reduce` is disabled | 68 |
| No XCCL | 61 |
| No `sycl_ext_oneapi_graph` | 43 |
| Other | 45 |
| Sparse tensors are not enabled | 35 |
| Less accurate results | 7 |
| Local memory over 64 KB | 3 |

"Other" are mostly environment issues, `repeat_interleave`, and event profiling. Failures of `test_xpu.py` which are caused by missing features of libsycl are included in the table. The first run after a build is slower since kernels are not in the cache of the GPU driver yet; the files listed by name took about 40 minutes, without gradient tests of complex128, which take 15 more. These results were collected in several runs, not with a single `--all`. Reasons were assigned by the text of errors, the runner prints them for each file.

# 7. How unsupported features are cut off

To keep rebases cheap, prefer these mechanisms in the order given over editing upstream code:

1. **Overlay header** [c10/xpu/libsycl_compat/sycl/sycl.hpp](c10/xpu/libsycl_compat/sycl/sycl.hpp). It is found before `sycl/sycl.hpp` of LLVM, includes it, defines `PYTORCH_LIBSYCL_COMPAT` and adds missing SYCL declarations. Math functions are implemented with SPIR-V OpenCL builtins (`__spirv_ocl_*`). Local memory is an array of a fixed size, see [Known limitations](#8-known-limitations). Host APIs which can't be implemented throw an exception.
2. **Operator allowlist** `cmake/xpu_op_allowlist.txt`. It lists operators registered for XPU with `BUILD_EAGER_MODE=OFF`; `native_functions.yaml` is not modified. Kernel sources which clang can't build are excluded in `src/ATen/CMakeLists.txt` of torch-xpu-ops.
3. **Guards in place** for everything else: with the DPC++ feature macro (`SYCL_EXT_*`) if DPC++ defines one, or with `PYTORCH_LIBSYCL_COMPAT` otherwise. Check that the macro really exists in DPC++, or the feature gets silently disabled for `icpx` as well.

Free function kernels are not supported by LLVM. Prefer releases and kernels which do not use them.

# 8. Known limitations

* `has_fp16` and `has_fp64` device properties are reported as 0 by libsycl, though kernels with double do run.
* Device properties which libsycl can't query have placeholder values, for example sub-group sizes.
* Barriers and event queries wait on host: correct, but slower.
* Failed `assert` and `SYCL_KERNEL_ASSERT` in kernels are ignored since libsycl has no device assert: the overlay header provides an empty `__assert_fail`. Mind this when enabling operators which check indices this way.
* One unresolved symbol in a kernel library fails JIT of all kernels in it with `ZE_RESULT_ERROR_MODULE_LINK_FAILURE`. Look for `Unresolved Symbol` in the output. The usual reason is a libm function called through `std::`, see `cabs` in the overlay header for an example of a fix.
* `sycl::local_accessor` is limited to 64 KB for all accessors of a kernel, larger requests throw an exception. Kernels which use it always occupy 64 KB of local memory. For example, `index_add` for complex128 with more than 16 indices does not work.
* Float32 division of tensors is not correctly rounded: results may differ from CPU in the last digits. With `rounding_mode="trunc"` the result can be off by 1, also for integers which are divided as float32. clang does not have the `-foffload-fp32-prec-div` and `-foffload-fp32-prec-sqrt` options of DPC++. Float64 division is exact.
* Complex math functions do not work: `exp`, `log`, `sqrt`, `pow`, `sin`, `tanh` and similar for complex types fail with `ZE_RESULT_ERROR_MODULE_LINK_FAILURE`. `std::complex` calls `cexp`, `cpow` and others from libm, which is not available on device. Arithmetic and `abs` of complex types work. Functions for real types are builtins due to `-fno-math-errno`, or are defined in the overlay header.
* `softmax`, `log_softmax`, batch, layer, RMS and weight normalization, `repeat_interleave`, int4 `mm` are not built. They need group functions, multi-dimensional `local_accessor` and other features which the overlay header does not have, or free function kernels.
* Matrix multiplication, convolution and most of attention need oneDNN, which is disabled.
* 16 of the operators in the allowlist run on CPU since oneMKL is disabled: FFT, `dot`, `vdot`, and dense linear algebra such as `linalg_inv_ex` and `linalg_solve_triangular`.
* Sparse, nested and quantized tensors are disabled. 15 operators in the allowlist are registered, but not usable because of this or since they need `bmm`: `_to_sparse` and its variants, nested tensor helpers, `quantize_per_tensor`, `quantize_per_channel` and `_scaled_dot_product_efficient_attention`.
* Features which need DPC++ extensions throw an exception or are not built: XPUGraph, expandable segments, IPC, peer-to-peer access, stream priorities, query of free memory. Device lookup by pointer (`sycl::get_pointer_type`), used by DLPack and COW tensors, throws as well. libsycl reports that the device does not support profiling of events.
* `[[sycl::reqd_sub_group_size]]` is ignored by clang. Kernels got sub-groups of 32 work-items on the reference GPU, no failures because of this were found.
* A kernel can't be submitted with an empty range: libsycl fails on an assert. DPC++ ignores such kernels.
* Unsigned overflow checks such as `a + b < a` in kernels, checks of `i > 0` next to `i - 1`, and some simple counting loops fail with `undefined reference to __spirv_IAddCarry`: LLVM turns them into `OpIAddCarry`, which is not supported by the GPU driver (checked with IGC 2.11.54). `__builtin_add_overflow`, `__builtin_sub_overflow` and `__builtin_mul_overflow` for unsigned integers fail as well, even with `-O0`. By the code, IGC supports these instructions since 2.39 (addition and subtraction) and 2.43 (multiplication), if it is built with a recent SPIRV-LLVM-Translator, where their support was added. Newer drivers were not tried. The instruction is formed by the CodeGenPrepare pass of LLVM: `llc -disable-cgp` avoids it, except for the builtins. A possible fix in LLVM, not tested, is to override `shouldFormOverflowOp` in `SPIRVTargetLowering` to return `false`, builtins would still fail. See workarounds in `Reduce.h`, `Philox4x32.h`, `UniqueKernels.cpp`, `UnfoldBackwardKernels.cpp` and `AveragePool3dKernels.cpp` of torch-xpu-ops.
* GPU driver crashes on some kernels compiled with `-O0`, for example `min` and `max`.
* `index_reduce` is disabled: it gives wrong results for more than 16 indices since the kernels sum values in local memory for all types of reduction. This is an issue of torch-xpu-ops, its `main` had the same code on 2026-12-28.
* `embedding_renorm_`, which implements `max_norm` of embeddings, may scale a row twice if its index is repeated in different rows of 2D indices, for example `[[1, 3], [1, 7]]`: indices are sorted only along the last dimension. This is an issue of torch-xpu-ops, its `main` had the same code on 2026-12-29.
* `min` and `max` miss memory fences between work-groups, which were added later in [torch-xpu-ops#6187](https://github.com/intel/torch-xpu-ops/pull/6187).
* Ahead-of-time compilation does not work. clang accepts only names such as `xe-pvc` and passes them to `ocloc` as is, but `ocloc` of the tested driver (25.18) knows only `pvc`. With a wrapper which translates the name the build works, but the program fails with `Incompatible device image`: libsycl loads only SPIR-V images (`checkDeviceImageValidity` in `program_manager.cpp`). Newer versions of `ocloc` were not checked.
* Builds with `icpx` and `dpclang` from these branches were not verified.

# 9. Next steps

1. Matrix multiplication and convolution: check if oneDNN can be built with upstream clang.
2. `softmax` and `log_softmax`, then normalization: extend `local_accessor` and add group functions to the overlay header.
3. Complex math functions: implement them in the overlay header, or build `libc` of LLVM for SPIR-V if it has them.
4. Fix `index_reduce` and `embedding_renorm_` in torch-xpu-ops.

The full list is in [XPU_CLANG/SUMMARY.md](XPU_CLANG/SUMMARY.md#9-next-steps).

# 10. Maintenance

Keep this document and [XPU_CLANG/SUMMARY.md](XPU_CLANG/SUMMARY.md) in sync with the code and with each other. Any new work on top has to update both of them: numbers of operators and tests, limitations, issues, LLVM version and next steps.

To enable an operator:

1. Add its name with overload to `cmake/xpu_op_allowlist.txt`.
2. Remove its kernel sources from the `BUILD_EAGER_MODE` filters in `third_party/torch-xpu-ops/src/ATen/CMakeLists.txt` if they are there.
3. Rebuild and run `XPU_CLANG/tools/check_kernels.py`: missing device functions show up only at runtime otherwise.
4. Run tests of the operator from the [PyTorch test suite](#pytorch-test-suite) and all of the [Extended tests](#6-extended-tests).

After an LLVM update:

1. Drop entities implemented by libsycl from the overlay header. Redefinition or ambiguity errors point to them.
2. Check if guards with `PYTORCH_LIBSYCL_COMPAT` are still needed.
3. Repeat [Verify](#5-verify) and update [Current state](#1-current-state).
4. Update [Appendix A](#appendix-a-key-llvm-prs), first of all check the PRs to watch. To list new changes: `git log --oneline <old>..<new> -- libsycl` and `git log --oneline -i --grep=sycl <old>..<new> -- clang llvm offload`.

To rebase on a new PyTorch release:

1. Take the torch-xpu-ops commit from `third_party/xpu.txt` of the release and rebase the torch-xpu-ops branch on it.
2. Rebase the PyTorch branch and set `third_party/xpu.txt` to the name of the new torch-xpu-ops branch.
3. Drop torch-xpu-ops commits which the release already has. These are cherry-picked from upstream: `Remove -fsycl-host-compiler, use pure icpx compilation (#2994)`, `build: fix build with dpclang after streamlining device compilation (#5053)` and `build: expose USE_SYCLTLA as an option (#5175)`.
4. Mind that the reduce kernels in `main` of torch-xpu-ops were moved to free functions ([#6346](https://github.com/intel/torch-xpu-ops/pull/6346)), which LLVM does not support.

# Appendix A. Key LLVM PRs

SYCL-related changes merged between LLVM `35854f82e5ce` (2026-08-08), where this work started, and `fef0f6b1288c` (2026-12-28), which is the tested commit and includes all of the merged PRs below. This is a selection of what matters for PyTorch, not a full list.

## Required

PyTorch, torch-xpu-ops or the overlay header do not build or do not work correctly without these.

| PR | Title | Merged | Notes |
|---|---|---|---|
| [#216863](https://github.com/llvm/llvm-project/pull/216863) | [libsycl] add sycl_khr_default_context | 2026-08-19 | `platform::khr_get_default_context()`, used to create the device context in `c10/xpu/XPUFunctions.cpp` |
| [#218089](https://github.com/llvm/llvm-project/pull/218089) | [clang][SYCL] Enable -fno-gpu-rdc for SYCL | 2026-09-03 | Device code is finalized while compiling each source file. torch-xpu-ops relies on it to skip the separate device link step. Builds on [#215437](https://github.com/llvm/llvm-project/pull/215437) and [#216419](https://github.com/llvm/llvm-project/pull/216419) |
| [#216754](https://github.com/llvm/llvm-project/pull/216754) | [libsycl] add initial sycl::handler impl | 2026-09-02 | `queue::submit` with a command group, all kernels are submitted this way (`sycl_kernel_submit` in `comm/SYCLHelpers.h`) |
| [#221763](https://github.com/llvm/llvm-project/pull/221763) | [libsycl] Add queue constructors with context. | 2026-09-11 | Queues are created from context and device in `c10/xpu/XPUStream.cpp` |
| [#213468](https://github.com/llvm/llvm-project/pull/213468) | [libsycl] USM Aligned allocation functions | 2026-09-11 | `aligned_alloc_device` and `aligned_alloc_host`, used by device and host allocators |
| [#217933](https://github.com/llvm/llvm-project/pull/217933) | [libsycl] Implement USM fill & memset queue API | 2026-09-18 | `queue::memset`, used in `comm/Memory.h` |
| [#229384](https://github.com/llvm/llvm-project/pull/229384) | [Offload][L0] Include context allocations in kernel indirect access flags | 2026-10-07 | Fixes USM pointers captured by kernels. Avoid LLVM between [#224930](https://github.com/llvm/llvm-project/pull/224930) (2026-09-22), which introduced the problem, and this fix |
| [#234983](https://github.com/llvm/llvm-project/pull/234983) | [libsycl] Implement queue::copy and handler::copy | 2026-10-30 | `queue::copy`, used for device to device copy in `Copy.cpp` |
| [#232668](https://github.com/llvm/llvm-project/pull/232668) | [libsycl] implement property_list for sycl::queue | 2026-11-04 | `property::queue::in_order` and `enable_profiling`. `property_list` was a placeholder before |
| [#244699](https://github.com/llvm/llvm-project/pull/244699) | [libsycl] Extend supported device info queries | 2026-11-30 | Most of the device properties read by `c10/xpu/XPUFunctions.cpp`. The overlay header uses its `DeviceInfoDesc` to add the missing ones |

## Related

Not strictly required, but useful to know about.

| PR | Title | Merged | Notes |
|---|---|---|---|
| [#218971](https://github.com/llvm/llvm-project/pull/218971) | [libsycl] Add group_barrier function. | 2026-09-11 | Used by reductions, `nonzero` and many other kernels |
| [#200849](https://github.com/llvm/llvm-project/pull/200849) | [clang][SYCL] Implement address space attributes for SYCL | 2026-09-18 | Building block for `local_accessor`, `multi_ptr` and `atomic_ref`, which are implemented in the overlay header for now |
| [#224885](https://github.com/llvm/llvm-project/pull/224885) | [libsycl] Add $ORIGIN to RPATH for libLLVMSYCL | 2026-09-24 | libsycl finds liboffload without `LD_LIBRARY_PATH` |
| [#228099](https://github.com/llvm/llvm-project/pull/228099) | [libsycl] Take MDataCollectionMutex in getDeviceKernelInfo() | 2026-10-05 | Fixes a race of kernel launch with loading of libraries with kernels |
| [#218528](https://github.com/llvm/llvm-project/pull/218528) | [Driver][SYCL] Link libclang_rt.builtins.bc for spirv64 at compile time via getDeviceLibs | 2026-10-24 | Compiler runtime functions in kernels. Skipped if the library is not there ([#236556](https://github.com/llvm/llvm-project/pull/236556)), which is the case for the LLVM configuration in this document |
| [#235817](https://github.com/llvm/llvm-project/pull/235817) | [Offload][L0] Swap Level Zero NAME/PRODUCT_NAME | 2026-10-29 | Device name is reported as marketing name, as with DPC++ |
| [#242098](https://github.com/llvm/llvm-project/pull/242098) | [clang-linker-wrapper][SYCL] Support relocatable linking | 2026-11-14 | `clang++ -fsycl -r`. Not used, see [How SYCL kernels are built](#how-sycl-kernels-are-built) |
| [#208958](https://github.com/llvm/llvm-project/pull/208958) | [Clang][SYCL] Call sycl_kernel_launch with a kernel info type rather than a kernel name type. | 2026-11-30 | Changes the interface between clang and libsycl: always build both from the same commit |
| [#250686](https://github.com/llvm/llvm-project/pull/250686) | [SYCL] Allow declaration of Dynamic Local Memory | 2026-12-14 | Building block for `local_accessor` |

## To watch

Not available in the tested commit. Status is as of 2026-12-28.

| PR | Title | Status | Notes |
|---|---|---|---|
| [#245670](https://github.com/llvm/llvm-project/pull/245670) | [libsycl] Implement local_accessor | Open | Replaces the implementation with a fixed size of local memory in the overlay header |
| [#238751](https://github.com/llvm/llvm-project/pull/238751) | [libsycl] Add sycl::half | Reverted | Merged on 2026-11-18 and reverted on the same day by [#243912](https://github.com/llvm/llvm-project/pull/243912) because of failures on Windows. Also makes `has_fp16` and `has_fp64` correct. Once relanded, drop `half` from the overlay header |
