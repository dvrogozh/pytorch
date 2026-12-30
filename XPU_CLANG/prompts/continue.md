# Prompt: continue work

Starts the next step of the work. Before using it:

* Update "Task" and "Done means". The example is for `softmax` from "Next steps" in [XPU_CLANG.md](../../XPU_CLANG.md).
* PyTorch has to be built already, see [replicate.md](replicate.md) for a new machine.

```
Continue enabling PyTorch XPU with upstream LLVM clang. Read XPU_CLANG.md and
XPU_CLANG/HANDOFF.md fully before you start, and follow "Rules of the work".

First check the starting point: this repository and third_party/torch-xpu-ops are
on branch clang-2.14 and clean, PyTorch is built from it, and
XPU_CLANG/tests/run.py passes. If not, stop and tell me.

Work in the local clang-2.14 branches of both repositories. Do not change commits
which are pushed already, and do not change branches of the previous steps.

Task: enable softmax and log_softmax. Extend the overlay header with what they need.

Done means:
- softmax and log_softmax tests of test/test_ops.py and test/test_modules.py pass
- XPU_CLANG/tests/run.py passes, and check_kernels.py has no new failures
- C++ tests have no failures except for the known ones from "Verify"
- XPU_CLANG.md and XPU_CLANG/SUMMARY.md are both updated and agree with each other:
  numbers of operators and tests, limitations, issues and next steps
- the step is added to the log in HANDOFF.md

Commit in small new commits, do not amend existing ones and do not push. Show me a
short plan before you change code, and stop for my review at the end.
```
