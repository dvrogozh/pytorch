# PyTorch XPU with upstream LLVM clang

Goal: build the PyTorch XPU backend with upstream LLVM clang and its SYCL runtime (libsycl) instead of the Intel DPC++ compiler (`icpx`). SYCL support in LLVM is not complete, so PyTorch features which LLVM does not support yet are cut off, and are returned as LLVM matures.

Contents:

1. [Current state](#1-current-state)
2. [Setup](#2-setup): the only section with machine-specific values
3. [Build LLVM](#3-build-llvm)
4. [Build PyTorch](#4-build-pytorch)
5. [Verify](#5-verify)
6. [How unsupported features are cut off](#6-how-unsupported-features-are-cut-off)
7. [Known limitations](#7-known-limitations)
8. [Next steps](#8-next-steps)
9. [Maintenance](#9-maintenance)
10. [Experiment: device link with -r](#10-experiment-device-link-with--r): specific to this branch
11. [Appendix A. Key LLVM PRs](#appendix-a-key-llvm-prs)

# 1. Current state

Update this section on each rebase or LLVM update.

| Component | Repository | Branch | Based on |
|---|---|---|---|
| PyTorch | https://github.com/dvrogozh/pytorch | `clang-2.14-with-r-option` | `clang-2.14-1`, which is `release/2.14` at `8e712d00397` with clang support |
| torch-xpu-ops | https://github.com/dvrogozh/torch-xpu-ops | `clang-2.14-with-r-option` | `clang-2.14-1`, which is `9022a8338` (pin of PyTorch 2.14) with clang support |
| LLVM | https://github.com/llvm/llvm-project | `main` | tested at `fef0f6b1288c`, no local patches |

The `-1` suffix in branch names is a step number. Step branches might exist only locally; the final branch to be pushed is `clang-2.14`.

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

git clone -b clang-2.14-with-r-option https://github.com/dvrogozh/pytorch.git $PYTORCH_SRC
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

For Release build replace `DEBUG=1 CMAKE_BUILD_TYPE=Debug` with `CMAKE_BUILD_TYPE=Release`. Both modes are verified. They share the `build` directory, so switching between them rebuilds almost everything.


* `XPU_SYCL_COMPILER=clang` selects upstream clang
* `BUILD_EAGER_MODE=OFF` builds only the operators in `cmake/xpu_op_allowlist.txt`
* `USE_KINETO=0`, `USE_ONEMKL_XPU=0`, `USE_MKLDNN=0` disable components which need DPC++ or oneAPI
* `USE_SYCLTLA=0` disables SYCL-TLA kernels (flash attention) which need DPC++. Debug build disables them anyway, Release build does not

Remove the `build` directory after switching to a different SYCL compiler.

## How SYCL kernels are built

This describes the main branch, `clang-2.14-1`. This branch builds with `-fgpu-rdc` and `-r` by default, see [the experiment](#10-experiment-device-link-with--r).

1. Each source file with kernels is compiled by `clang++ -fsycl -fno-gpu-rdc -c`. Device code is linked and finalized to SPIR-V right there and is embedded in the object file (`.sycl_fatbin` section).
2. Object files are linked by the host compiler (`g++`) as usual. Debug build makes a separate library for each source file with kernels, Release build puts all kernels in `libtorch_xpu.so`.
3. GPU driver compiles SPIR-V on the first use of a kernel (JIT). There is no ahead-of-time compilation.

`-fgpu-rdc`, the default of clang, does not work with the link by `g++`: kernels are not found at runtime. It requires an additional device link step with `clang++ -fsycl -r`. This would be needed only if kernels call device functions defined in other source files, which torch-xpu-ops does not do.

# 5. Verify

Run from outside of `$PYTORCH_SRC`.

Must work:

```
python -c "import torch"
python -c "import torch; print(torch.xpu.is_available())"
python -c 'import torch; t = torch.tensor([1.0, 2.0, 3.0], device="xpu:0")'
python -c 'import torch; t = torch.tensor([1.0, -2.0, 3.0], device="xpu:0"); print(torch.abs(t).to(torch.int32).cpu())'
```

Not working yet:

```
# fails on ne.Scalar_out which is not in cmake/xpu_op_allowlist.txt
python -c 'import torch; t = torch.tensor([1.0, 2.0, 3.0], device="xpu:0"); print(t)'
```

C++ tests:

```
for t in $PYTORCH_SRC/build/bin/c10_xpu_* $PYTORCH_SRC/build/bin/xpu_*; do $t; done
```

Known failures:

| Test | Reason |
|---|---|
| `XPUDeviceTest.PointerGetDevice`, `XpuDeviceTest.getDeviceFromPtr`, `XpuDeviceTest.getGlobalIdxFromDevice` | no `sycl::get_pointer_type` in libsycl |
| `XPUGuardTest.EventBehavior` | no event profiling in libsycl |
| `XpuGeneratorTest.testRNGForking` | `normal_` is not in the allowlist |

# 6. How unsupported features are cut off

To keep rebases cheap, prefer these mechanisms in the order given over editing upstream code:

1. **Overlay header** `c10/xpu/libsycl_compat/sycl/sycl.hpp`. It is found before `sycl/sycl.hpp` of LLVM, includes it, defines `PYTORCH_LIBSYCL_COMPAT` and adds missing SYCL declarations. Math functions are implemented with SPIR-V OpenCL builtins (`__spirv_ocl_*`). Host APIs which can't be implemented throw an exception.
2. **Operator allowlist** `cmake/xpu_op_allowlist.txt`. It lists operators registered for XPU with `BUILD_EAGER_MODE=OFF`; `native_functions.yaml` is not modified. Kernel sources are selected in `src/ATen/CMakeLists.txt` of torch-xpu-ops.
3. **Guards in place** for everything else: with the DPC++ feature macro (`SYCL_EXT_*`) if DPC++ defines one, or with `PYTORCH_LIBSYCL_COMPAT` otherwise. Check that the macro really exists in DPC++, or the feature gets silently disabled for `icpx` as well.

Free function kernels are not supported by LLVM. Prefer releases and kernels which do not use them.

# 7. Known limitations

* `has_fp16` and `has_fp64` device properties are reported as 0 by libsycl, though kernels with double do run.
* Device properties which libsycl can't query have placeholder values, for example sub-group sizes.
* Barriers and event queries wait on host: correct, but slower.
* Failed `assert` and `SYCL_KERNEL_ASSERT` in kernels are ignored since libsycl has no device assert: the overlay header provides an empty `__assert_fail`. Mind this when enabling operators which check indices this way.
* One unresolved symbol in a kernel library fails JIT of all kernels in it with `ZE_RESULT_ERROR_MODULE_LINK_FAILURE`. Look for `Unresolved Symbol` in the output. The usual reason is a libm function called through `std::`, see `cabs` in the overlay header for an example of a fix.
* Kernels which use `sycl::local_accessor` can't be built, for example `RandpermKernel.cpp` and `TransposeKernel.cpp`.
* Builds with `icpx` and `dpclang` from these branches were not verified.

# 8. Next steps

1. Enable operators needed to print a tensor, starting with `ne.Scalar_out`.
2. Enable `view_as_real` needed by `abs` for complex types.

# 9. Maintenance

To enable an operator:

1. Add its name with overload to `cmake/xpu_op_allowlist.txt`.
2. Add its kernel sources to the `BUILD_EAGER_MODE` filters in `third_party/torch-xpu-ops/src/ATen/CMakeLists.txt`.
3. Rebuild and run the operator: missing device symbols show up only at runtime.

After an LLVM update:

1. Drop entities implemented by libsycl from the overlay header. Redefinition or ambiguity errors point to them.
2. Check if guards with `PYTORCH_LIBSYCL_COMPAT` are still needed.
3. Repeat [Verify](#5-verify) and update [Current state](#1-current-state).
4. Update [Appendix A](#appendix-a-key-llvm-prs), first of all check the PRs to watch. To list new changes: `git log --oneline <old>..<new> -- libsycl` and `git log --oneline -i --grep=sycl <old>..<new> -- clang llvm offload`.

To rebase on a new PyTorch release:

1. Take the torch-xpu-ops commit from `third_party/xpu.txt` of the release and rebase the torch-xpu-ops branch on it.
2. Rebase the PyTorch branch and set `third_party/xpu.txt` to the name of the new torch-xpu-ops branch.
3. Drop torch-xpu-ops commits which the release already has. These are cherry-picked from upstream: `Remove -fsycl-host-compiler, use pure icpx compilation (#2994)` and `build: expose USE_SYCLTLA as an option (#5175)`.

# 10. Experiment: device link with -r

Question: does PyTorch work if SYCL objects of each library are linked by `clang++ -fsycl -r`, both with `-fgpu-rdc` and `-fno-gpu-rdc`?

Answer: yes, in both modes. With `-fgpu-rdc` the `-r` step is mandatory as long as the final link is done by `g++`. With `-fno-gpu-rdc` it works, but gives nothing. The recommendation for the main branch is to stay with `-fno-gpu-rdc` without `-r`.

## Setup

Two options are added to torch-xpu-ops, effective only with `XPU_SYCL_COMPILER=clang`. Set them on the build command line along with the others:

| Option | Default in this branch | Meaning |
|---|---|---|
| `USE_SYCL_RDC` | 1 | `-fgpu-rdc` if 1, `-fno-gpu-rdc` if 0 |
| `USE_SYCL_RELOCATABLE_LINK` | 1 | Link SYCL objects of each library with `clang++ -fsycl -f[no-]gpu-rdc -r` |

`USE_SYCL_RDC=0 USE_SYCL_RELOCATABLE_LINK=0` is the same as the main branch.

The `-r` step takes the place of `-fsycl-link` of DPC++ in `SYCL_LINK_DEVICE_OBJECTS` (`cmake/Modules/FindSYCL.cmake`). There is one difference: the output of `-r` has host code of all the input objects as well, so it replaces them in the final link rather than being added to them. The final link is still done by `g++`.

Tested on 2026-12-28 with LLVM `fef0f6b1288c` on Intel Data Center GPU Max 1550, 96 CPU cores, with 25 source files with kernels. Debug build makes a library from each of them, so `-r` gets one object at a time. Release build is more representative: `-r` merges all 25 objects to one, which goes to the `libtorch_xpu_ops.a` static library and then to `libtorch_xpu.so`.

## Results

Python checks are import, tensor creation, copy, `view`, `abs` with 8 data types, conversion to 10 data types and stream synchronization.

| Build | Flags | Builds | Python checks | C++ test programs |
|---|---|---|---|---|
| Release | `-fgpu-rdc -r` | yes | 24 of 24 | 7 of 11 |
| Release | `-fno-gpu-rdc -r` | yes | 24 of 24 | 7 of 11 |
| Release | `-fgpu-rdc` | yes | **6 of 24** | 7 of 11 |
| Release | `-fno-gpu-rdc` (main branch) | yes | 24 of 24 | 7 of 11 |
| Debug | `-fgpu-rdc -r` | yes | 24 of 24 | 7 of 11 |
| Debug | `-fno-gpu-rdc -r` | yes | 24 of 24 | 7 of 11 |
| Debug | `-fgpu-rdc` | yes | **6 of 24** | 7 of 11 |
| Debug | `-fno-gpu-rdc` (main branch) | yes | 24 of 24 | 7 of 11 |

C++ tests fail for the reasons listed in [Verify](#5-verify), the same in all the modes. They do not depend on kernels.

`-fgpu-rdc` without `-r` fails silently at build time and throws on the first use of any kernel: `No registered device image provides kernel ...`. `g++` drops unlinked device code from the output.

Cost in Release build, single run:

| Flags | `-r` step | From the first kernel compiled to the last one linked | Device images | First `abs` | First conversion |
|---|---|---|---|---|---|
| `-fgpu-rdc -r` | 18 s | 68 s | 31.5 MB | 7.1 s | 27.4 s |
| `-fno-gpu-rdc -r` | 3 s | 56 s | 31.0 MB | 7.1 s | 27.5 s |
| `-fno-gpu-rdc` (main branch) | - | 52 s | 31.0 MB | 7.1 s | 27.4 s |

* First use is the JIT time without the persistent cache of the driver, median of 5 runs. It does not depend on the mode since by default device code is split to a module per source file even after it was linked together. It is long because all kernels of a source file are compiled on the first use of any of them.
* With `-fgpu-rdc -r` device code of the whole library is finalized in one step. It has to be repeated after a change in any of the files.

## Device functions shared between source files

This is the only thing which `-r` makes possible. PyTorch does not use it, so it was checked on a small test: a kernel in one file calls a `[[clang::sycl_external]]` function defined in another, with the objects put to a static library and linked by `g++`.

| Flags | Kernels in self-contained files | Kernel calls a function from another file |
|---|---|---|
| `-fgpu-rdc -r` | works | works |
| `-fno-gpu-rdc -r` | works | fails: `ZE_RESULT_ERROR_MODULE_LINK_FAILURE` |
| `-fgpu-rdc` | fails: kernel is not found | fails: kernel is not found |
| `-fno-gpu-rdc` | works | fails: `ZE_RESULT_ERROR_MODULE_LINK_FAILURE` |

## Ahead-of-time compilation

Checked only on the same small test and only partially. `ocloc` 25.18.1 does not know GPU names used by clang (`xe-pvc`), so it was called through a wrapper which translates them.

* `--offload-arch=xe-pvc` and `--offload-arch=xe-pvc,xe-bmg-g21` build in all the modes.
* `-r` does not reduce the number of `ocloc` calls: it is one per source file and GPU. With `-fgpu-rdc` they move from the compilation of source files to the `-r` step.
* The result does not run in any of the modes, including the one of the main branch: libsycl throws `Incompatible device image`. The reason was not investigated. It might be the old `ocloc` or the wrapper.

## Not checked

* Windows: LLVM does not support `-r` there.
* Full set of PyTorch operators: most of them can't be built with upstream clang yet.
* `--module-split-mode` other than the default.
* Builds with `icpx`: its code path should be the same as before, but it was not built.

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
| [#218971](https://github.com/llvm/llvm-project/pull/218971) | [libsycl] Add group_barrier function. | 2026-09-11 | Used by many kernels which are not in the allowlist yet |
| [#200849](https://github.com/llvm/llvm-project/pull/200849) | [clang][SYCL] Implement address space attributes for SYCL | 2026-09-18 | Building block for `local_accessor`, `multi_ptr` and `atomic_ref` |
| [#224885](https://github.com/llvm/llvm-project/pull/224885) | [libsycl] Add $ORIGIN to RPATH for libLLVMSYCL | 2026-09-24 | libsycl finds liboffload without `LD_LIBRARY_PATH` |
| [#228099](https://github.com/llvm/llvm-project/pull/228099) | [libsycl] Take MDataCollectionMutex in getDeviceKernelInfo() | 2026-10-05 | Fixes a race of kernel launch with loading of libraries with kernels |
| [#218528](https://github.com/llvm/llvm-project/pull/218528) | [Driver][SYCL] Link libclang_rt.builtins.bc for spirv64 at compile time via getDeviceLibs | 2026-10-24 | Compiler runtime functions in kernels. Skipped if the library is not there ([#236556](https://github.com/llvm/llvm-project/pull/236556)), which is the case for the LLVM configuration in this document |
| [#235817](https://github.com/llvm/llvm-project/pull/235817) | [Offload][L0] Swap Level Zero NAME/PRODUCT_NAME | 2026-10-29 | Device name is reported as marketing name, as with DPC++ |
| [#242098](https://github.com/llvm/llvm-project/pull/242098) | [clang-linker-wrapper][SYCL] Support relocatable linking | 2026-11-14 | `clang++ -fsycl -r`. Used only in [the experiment](#10-experiment-device-link-with--r) |
| [#208958](https://github.com/llvm/llvm-project/pull/208958) | [Clang][SYCL] Call sycl_kernel_launch with a kernel info type rather than a kernel name type. | 2026-11-30 | Changes the interface between clang and libsycl: always build both from the same commit |
| [#250686](https://github.com/llvm/llvm-project/pull/250686) | [SYCL] Allow declaration of Dynamic Local Memory | 2026-12-14 | Building block for `local_accessor` |

## To watch

Not available in the tested commit. Status is as of 2026-12-28.

| PR | Title | Status | Notes |
|---|---|---|---|
| [#245670](https://github.com/llvm/llvm-project/pull/245670) | [libsycl] Implement local_accessor | Open | Needed by `RandpermKernel.cpp`, `TransposeKernel.cpp` and many other kernels |
| [#238751](https://github.com/llvm/llvm-project/pull/238751) | [libsycl] Add sycl::half | Reverted | Merged on 2026-11-18 and reverted on the same day by [#243912](https://github.com/llvm/llvm-project/pull/243912) because of failures on Windows. Also makes `has_fp16` and `has_fp64` correct. Once relanded, drop `half` from the overlay header |
