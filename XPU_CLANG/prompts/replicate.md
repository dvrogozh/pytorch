# Prompt: replicate results

Checks that the build and the tests can be repeated from the document, for example on another machine. Before using it:

* Replace `<path>` with values for your machine.
* Both PyTorch and torch-xpu-ops branches have to be pushed: the build fetches torch-xpu-ops by the branch name from `third_party/xpu.txt`.
* Use a new clone and a new virtual environment, otherwise an existing build is reused and little is verified.

```
Replicate the PyTorch XPU build with upstream LLVM clang described in XPU_CLANG.md
in this repository (branch clang-2.14). Read XPU_CLANG.md fully before you start.

Setup on this machine:
- LLVM source: <path>, install prefix: <path> (build it if it is not there)
- Python virtual environment: <path>

Steps:
1. Check that the machine matches "Setup": GPU, driver, tools. Report differences.
   Ask me before you install anything on the system.
2. Build LLVM if needed, at the commit from "Current state". Then build PyTorch
   in Debug mode, with exactly the commands from the document. Run builds in
   background and watch them with XPU_CLANG/tools/watch_build.sh.
3. Run everything from "Verify", then XPU_CLANG/tests/run.py and
   XPU_CLANG/tools/check_kernels.py.

Do not change source code, commit or push. If something fails, find the reason and
report it, do not work around it silently.

At the end give me a table: each check, expected result from the document, actual
result. List separately everything in the document that was wrong, missing or unclear.
```
