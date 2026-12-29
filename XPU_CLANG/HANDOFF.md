# Handoff log

Notes for an AI agent or an engineer who continues this work. [XPU_CLANG.md](../XPU_CLANG.md) describes the current state and how to build; read it first. This file has what is not obvious from there: rules of the work, how decisions were made, what was tried and did not work. Add to the log at each step, newest last.

# Rules of the work

* The goal is to keep future rebases cheap. Prefer the overlay header, the allowlist and filters over edits in upstream code.
* The published branch is `clang-2.14`, with the same name in PyTorch and torch-xpu-ops. Work goes in local step branches `clang-2.14-<step>`, created from it in both repositories. Set `third_party/xpu.txt` to the name of the step branch while working, and back to `clang-2.14` for publishing.
* A finished step stays as a local backup and is not changed anymore.
* Commits of `clang-2.14` which are pushed already are not amended, squashed or reordered. New work is added on top of them as new commits. How to arrange the new commits before they are published is decided by the owner of the branches each time: ask, do not assume that it is the same as before.
* Within a step add new commits, do not amend existing ones unless asked. Pushing is done by the owner of the branches.
* Fixes which can go upstream are separate commits: `__assert_fail` in `Macros.h`, the reduction tail in `Reduce.h` of torch-xpu-ops.
* Fixes from `main` of torch-xpu-ops are not cherry-picked unless they are needed to build. This was decided for `Reduce.h` (#6187, #6247).
* Build PyTorch only with the `pip install` command from XPU_CLANG.md, never with `ninja` or `cmake`.
* Rules of `CLAUDE.md` and `AI_POLICY.md` apply, in particular nothing is posted to GitHub without approval.

# How to work

A typical cycle to enable an operator:

1. Add the operator and its sources as described in "Maintenance" of XPU_CLANG.md. A host source file registers all operators it implements, so it often needs more kernels than the operator itself.
2. Build in background and run `tools/watch_build.sh`. A full Debug build takes about 6 minutes on 96 cores. A build which takes much longer is a sign of a problem: a wrong set of device flags once made it hang for 26 minutes.
3. Run `tools/check_kernels.py` for new kernels. It compiles their device code with `ocloc` and shows problems of the GPU driver without running kernels.
4. Add tests to `tests` and run `tests/run.py`. Then run the C++ tests from "Verify".

Useful to know:

* While configuring, cmake checks out the branch from `third_party/xpu.txt` in `third_party/torch-xpu-ops`. The branch name there has to match the branch you work on.
* To rewrite history without rebuilding everything, do it in a temporary `git worktree` and then switch the main tree: only files which differ get new timestamps. The build directory depends on them.
* A change of `cmake/xpu_op_allowlist.txt` regenerates headers and rebuilds from a few dozens to 600 files.
* Missing operators in tests are reported as `Could not run 'aten::...' with arguments from the 'XPU' backend`. This lists what to enable next.
* Neither `pytest` nor linters which need `lintrunner init` are installed in the reference environment. `clang-format` of LLVM works.
* Kernels are looked up by name at runtime. An attempt to replace a kernel with `LD_PRELOAD` silently runs the original one.
* Mind the order of options in `SYCL_COMPILE_FLAGS`: `-g -O0` of Debug build come late, so device options have no effect unless they are the last.

# Log

## Step 1, tensor printing

**Rebase from an older base to release/2.14.** The release was chosen since its torch-xpu-ops has reduce kernels which are not yet moved to free functions. Those are not supported by LLVM.

**Operators.** Editing `native_functions.yaml` was replaced by the allowlist in torchgen: the file changes all the time upstream and conflicts on each rebase.

**`__assert_fail`.** Debug build failed since `Macros.h` declared it for SYCL kernels in a way which conflicts with the C library. The declaration is not needed, so it was dropped. The overlay header provides an empty implementation.

**Device linking.** All combinations of `-fgpu-rdc`, `-fno-gpu-rdc` and `-r` were tried, see "How SYCL kernels are built" in XPU_CLANG.md. `-fno-gpu-rdc` without `-r` was chosen. There is no known reason to need `-r`, including ahead-of-time compilation, unless kernels start to call device functions from other source files.

**Printing of a tensor.** It needed about 20 operators and `local_accessor`, `atomic_ref`, sub-group functions in the overlay header. Problems on the way:

* The first print took minutes: all kernels of a source file were in one device image. Fixed with an image for each kernel.
* The GPU driver crashed on `min` and `max` with device code at `-O0`. Device code is compiled with `-O2` in Debug build too.
* With optimization the same kernels failed with `undefined reference to __spirv_IAddCarry`. LLVM turns the check `a + b < a` to `llvm.uadd.with.overflow` and then to `OpIAddCarry`, which the GPU driver does not support. There is a workaround in `Reduce.h`. A reproducer and a draft of an LLVM issue exist, the issue was not filed as of 2026-12-29. A fix in LLVM would be not to form this intrinsic for SPIR-V (`shouldFormOverflowOp`), which was not tried.
* `index_reduce` gave wrong `amax` and `amin` for more than 16 indices. It is a bug of torch-xpu-ops, not of clang: values are summed in local memory for all types of reduction. It was not reported and not checked with DPC++. The operator is guarded out.
* Atomics in the overlay header are available only to clang: gcc compiles host sources with the same header and has no `__scoped_atomic_*`.

## Step 2, creation of tensors, reductions and autograd

**Commits were rearranged.** Fixes made for printing were squashed to the initial commits. Sources are the same as in step 1.

**Operators.** `fill_`, `zero_`, `sum`, `mean`, `argmax`, `argmin`, and then `neg`, `sgn`, `isnan`, `sub`, `masked_fill_` which are used by gradients. No changes in kernels were needed. `ReduceOps.cpp` registers all reductions, so kernels of `cumsum`, `cumprod`, `prod`, `std` and others are built too, but their operators are not in the allowlist and were not run.

**PyTorch test suite.** `test_reductions.py` was tried. Almost all tests stop on missing random generators, see "Extended tests" in XPU_CLANG.md for numbers.

**Tests and tools** were moved from scratch files to this folder.

## What is next

1. `uniform_`, `random_`, `normal_`, then `torch.rand`, `torch.randn` and most of `test_reductions.py`. Add `le`, which is used by `assertEqual` on device. `XpuGeneratorTest.testRNGForking` has to pass with `normal_`.
2. `arange`.
3. `exp`, `sqrt`, `sin`, `where`. Then `softmax`, `relu`, `sort`, `randperm`. Check sub-group size assumptions in sorting: `reqd_sub_group_size` is ignored by clang.
4. `matmul` needs oneDNN, which is disabled for now.
5. Release build was verified at the end of step 1, but not since then.
