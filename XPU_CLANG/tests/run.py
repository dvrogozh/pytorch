"""Runs all tests of this folder in parallel, see "Extended tests" in XPU_CLANG.md."""
import argparse
import collections
import concurrent.futures
import os
import re
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run(file, *args, timeout=600):
    try:
        command = [sys.executable, file, *args]
        out, err = subprocess.PIPE, subprocess.STDOUT
        p = subprocess.run(command, cwd=HERE, stdout=out, stderr=err, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        return None, f"{(e.stdout or b'').decode(errors='replace')}\nTimeout after {timeout} s"


def discover(file):
    code, output = run(file, "--discover-tests")
    tests = re.findall(r"^\w+\.test_\w+$", output, re.MULTILINE)
    if code != 0 or not tests:
        sys.exit(f"{file}: no tests found, is XPU available?\n{output}")
    # One process for each data type: kernels are compiled in each process anew
    jobs = collections.defaultdict(list)
    for test in tests:
        name = test.partition(".")[2]
        jobs[file, name.rpartition("_xpu_")[2] or "other"].append(test)
    return jobs


def main():
    # Each process uses a few cores to compile kernels
    jobs = max(1, min(14, (os.cpu_count() or 1) // 6))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="test files, all by default")
    parser.add_argument("-j", "--jobs", type=int, default=jobs, help="number of processes, %(default)s by default")
    parser.add_argument("-l", "--logs", type=Path, help="folder to store output of the tests")
    args = parser.parse_args()
    files = [Path(f).name for f in args.files] or sorted(p.name for p in HERE.glob("test_*.py"))
    if args.logs:
        args.logs.mkdir(parents=True, exist_ok=True)

    start = time.time()
    total = failed = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = {k: v for found in pool.map(discover, files) for k, v in found.items()}
        futures = {pool.submit(run, file, *tests): (file, dtype, tests) for (file, dtype), tests in jobs.items()}
        for future in concurrent.futures.as_completed(futures):
            file, dtype, tests = futures[future]
            code, output = future.result()
            ran = re.search(r"^Ran (\d+) test", output, re.MULTILINE)
            ok = code == 0 and ran is not None and int(ran[1]) == len(tests)
            total += len(tests)
            failed += not ok
            print(f"{'ok' if ok else 'FAILED'}: {file} {dtype} ({len(tests)} tests)", flush=True)
            if not ok:
                print(output)
            if args.logs:
                (args.logs / f"{Path(file).stem}_{dtype}.log").write_text(output)
    print(f"{total} tests in {len(jobs)} processes, {failed} processes failed, {time.time() - start:.0f} s")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
