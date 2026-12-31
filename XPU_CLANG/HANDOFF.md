# Handoff log

Notes for an AI agent or an engineer who continues this work. [XPU_CLANG.md](../XPU_CLANG.md) describes the current state and how to build; read it first. This file has what is not obvious from there: rules of the work, how decisions were made, what was tried and did not work. Add to the log at each step, newest last.

# Rules of the work

* The goal is to keep future rebases cheap. Prefer the overlay header, the allowlist and filters over edits in upstream code.
* The published branch is `clang-2.14`, with the same name in PyTorch and torch-xpu-ops. Since step 3 the work goes directly in the local `clang-2.14`. Steps 1 and 2 were done in branches `clang-2.14-1` and `clang-2.14-2`, which stay as local backups and are not changed anymore.
* Commits of `clang-2.14` which are pushed already are not amended, squashed or reordered. New work is added on top of them as new commits. How to arrange the new commits before they are published is decided by the owner of the branches each time: ask, do not assume that it is the same as before.
* Pushing is done by the owner of the branches.
* XPU_CLANG.md and SUMMARY.md are kept in sync with new work and with each other. Work is not complete until both are updated: numbers of operators and tests, limitations, issues, LLVM version and next steps. Search both for old numbers, the same number is often in several places.
* Fixes which can go upstream are separate commits: `__assert_fail` in `Macros.h`, the reduction tail in `Reduce.h` of torch-xpu-ops.
* Fixes from `main` of torch-xpu-ops are not cherry-picked unless they are needed to build. This was decided for `Reduce.h` (#6187, #6247).
* Build PyTorch only with the `pip install` command from XPU_CLANG.md, never with `ninja` or `cmake`.
* Rules of `CLAUDE.md` and `AI_POLICY.md` apply, in particular nothing is posted to GitHub without approval.

# How to work

A typical cycle to enable an operator:

1. Add the operator and its sources as described in "Maintenance" of XPU_CLANG.md. A host source file registers all operators it implements, so it often needs more kernels than the operator itself.
2. Build in background and run `tools/watch_build.sh`. A full Debug build takes about 10 minutes on 96 cores. A build which takes much longer is a sign of a problem: a wrong set of device flags once made it hang for 26 minutes.
3. Run `tools/check_kernels.py` for new kernels. It compiles their device code with `ocloc` and shows problems of the GPU driver without running kernels.
4. Run tests of the operator from the PyTorch test suite with `tools/run_pytorch_tests.py`, and `tests/run.py`. Then run the C++ tests from "Verify".

Useful to know:

* While configuring, cmake checks out the branch from `third_party/xpu.txt` in `third_party/torch-xpu-ops`. The branch name there has to match the branch you work on.
* To rewrite history without rebuilding everything, do it in a temporary `git worktree` and then switch the main tree: only files which differ get new timestamps. The build directory depends on them.
* A change of `cmake/xpu_op_allowlist.txt` regenerates headers and rebuilds from a few dozens to 600 files.
* Missing operators in tests are reported as `Could not run 'aten::...' with arguments from the 'XPU' backend` or `The operator 'aten::...' is not currently implemented for the XPU device`. This lists what to enable next.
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

## Step 3, all operators which can be built

**Goal.** Run the PyTorch test suite, with only one or two line additions to the overlay header. What needs more was left for later.

**Operators.** All 149 kernel files which were not built before were compiled one by one. 103 compiled as is, 33 more after small additions to the overlay header, 13 can't be built. So filters in torch-xpu-ops now list what is excluded instead of what is included, and the allowlist has 713 operators. 682 of them run on GPU, 16 (FFT, dense linear algebra, `dot`) run on CPU without oneMKL, and 15 are registered but not usable since they depend on sparse, nested or quantized tensors or on `bmm`. An operator in the allowlist is not proof that it works: call it. `tests/test_not_usable.py` checks 14 of the 15, `_nested_compute_contiguous_strides_offsets` only computes sizes on CPU.

**`OpIAddCarry` again.** 321 device images of these kernels had it, found by `check_kernels.py`. Sources were random generators (carry of the Philox counter) and loops which LLVM rewrites. `clang-sycl-linker` does not accept `-mllvm`, so the sources were changed. The new Philox counter was compared with the old one on 10 million values. The reproducer was replaced by three small ones on 2026-12-30 (check, loop, builtin): loops are affected since Loop Strength Reduction makes them count up to 0, and unsigned overflow builtins fail even with `-O0`. The loop of `AveragePool3dKernels.cpp` was not reduced to a small case. To find which pass forms the instruction, get LLVM IR with `clang++ -fsycl -fsycl-device-only -O2 -emit-llvm -S` and compare the output of `llc -O2` with and without `-disable-cgp` (CodeGenPrepare) or `-disable-lsr` (Loop Strength Reduction). The problem is on the side of the driver: IGC reads SPIR-V with SPIRV-LLVM-Translator, which translates these instructions to code supported by IGC since [#2877](https://github.com/KhronosGroup/SPIRV-LLVM-Translator/pull/2877) for `OpIAddCarry` and `OpISubBorrow` (backported to LLVM 14-19 on 2026-05-26, our IGC uses LLVM 15) and since [#3963](https://github.com/KhronosGroup/SPIRV-LLVM-Translator/pull/3963) for `OpUMulExtended` (backported in September 2026). IGC has tests for them since 2.39.0 and 2.43.0. This was found by reading the code on 2026-12-30. Next step is to run the reproducers with a newer driver: if they work, the workarounds can be dropped once such a driver is required. `spirv-val` was not tried. The reproducers were run only on PVC. Offline compilation of the same kernels with `ocloc` fails with the same errors for `pvc`, `bmg` and `dg2`. The draft of the issue leaves out `llc`, `ocloc` and the possible fix on purpose.

**No libm on device.** Many float functions failed at runtime with unresolved symbols such as `expf`, though the same functions worked for double: the SPIR-V backend takes a call of `exp` as an OpenCL builtin, but does not know `expf`. By default clang keeps calls of libm since these set `errno`. `-fno-math-errno` for device code turns them into builtins. Seven functions without a builtin are defined in the overlay header. `ocloc` does not report unresolved functions, so `check_kernels.py` looks for them in SPIR-V on its own.

**Complex functions** were left out: these need real implementations. Using the generic versions of libstdc++ (`_GLIBCXX_USE_C99_COMPLEX`) was considered, but not tried: these are less accurate.

**`embedding_renorm_` did nothing.** Its kernel did not derive from `__SYCL_KER_CONFIG_CONVENTION__`, so its local memory was never allocated. It is a bug of torch-xpu-ops, `main` has another implementation as of 2026-12-29. Not checked with DPC++.

The operator has one more bug which was left as is: duplicates in different rows of 2D indices are not removed, and two work-groups scale the same row. It fails in about 80% of new processes in the first few calls, but almost never later. It looked like a wrong barrier at first, so repeat suspicious kernels in new processes.

**Known differences from CPU.** `div` with `rounding_mode="trunc"` because of float32 division, `digamma` next to its poles, `airy_ai` for large negative inputs, where the CPU result is not exact as well.

**Ahead-of-time compilation.** clang accepts only names such as `xe-pvc` and passes them to `ocloc` as is, but `ocloc` of the tested driver (25.18) knows only `pvc`. With a wrapper which translates the name the build works, but the program fails with `Incompatible device image`: libsycl loads only SPIR-V images (`checkDeviceImageValidity` in `program_manager.cpp`). `clang-sycl-linker` and the Level Zero plugin of liboffload have what is needed for native images. LLVM was not patched.

**All tests of PyTorch for XPU** were run at the end of the step: about 41000 can run, see [SUMMARY.md](SUMMARY.md#8-tests). Use `run_pytorch_tests.py --all` to repeat it. Tests of `test_xpu_expandable_segments.py` need a setting which the file makes only if it is run as a script, the runner does the same. Look for such code in other files if results are not as expected.

## What is next

See "Next steps" in XPU_CLANG.md. Besides that:

* Release build was verified at the end of step 1, but not since then.
* `TestXpuTrace.test_event_creation_callback` fails since addresses of an event do not match. It was not investigated.
