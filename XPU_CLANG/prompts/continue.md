# Prompt: continue work

Starts the next step of the work. Before using it:

* Update the step number in branch names, "Task" and the tests in "Done means". The example is for the first item of "What is next" in [HANDOFF.md](../HANDOFF.md).
* PyTorch has to be built already, see [replicate.md](replicate.md) for a new machine.

```
Continue enabling PyTorch XPU with upstream LLVM clang. Read XPU_CLANG.md and
XPU_CLANG/HANDOFF.md fully before you start, and follow "Rules of the work".

First check the starting point: this repository and third_party/torch-xpu-ops are
on branch clang-2.14 and clean, PyTorch is built from it, and
XPU_CLANG/tests/run.py passes. If not, stop and tell me.

Then create local branches clang-2.14-3 from clang-2.14 in both repositories and
work there. Do not change clang-2.14 and branches of the previous steps.

Task: enable uniform_, random_, normal_ and le, so that torch.rand and torch.randn
work on XPU.

Done means:
- new tests in XPU_CLANG/tests, and all tests there pass
- C++ tests have no failures except for the known ones from "Verify"
- sum/mean/argmax/argmin tests of test/test_reductions.py are rerun, and the
  numbers in XPU_CLANG.md are updated
- one-liners added to "Verify", and the step added to the log in HANDOFF.md

Commit in small new commits, do not amend existing ones and do not push. Show me a
short plan before you change code, and stop for my review at the end.
```
