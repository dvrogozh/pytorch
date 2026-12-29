"""Runs official PyTorch tests on XPU in parallel and groups failures by reason.

    python run_pytorch_tests.py -o results test_reductions.py test_ops.py -k compare_cpu

Unlike the test runner of PyTorch, continues after a crash or a hang of a test.
Results are stored as a line of JSON for each test: file, name, status, reason.
"""
import argparse
import collections
import concurrent.futures
import fnmatch
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2] / "test"


# ---- Worker: runs in a process of its own, reports to a file


def load_tests(file):
    path = TEST_DIR / file
    sys.path[:0] = [str(path.parent), str(TEST_DIR)]
    sys.argv = [str(path)]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)

    def flatten(suite):
        for item in suite:
            yield from flatten(item) if isinstance(item, unittest.TestSuite) else (item,)

    suite = unittest.TestLoader().loadTestsFromModule(module)
    return {".".join(t.id().split(".")[-2:]): t for t in flatten(suite)}


class Report(unittest.TestResult):
    def __init__(self, stream):
        super().__init__()
        self.out = stream

    def write(self, status, reason=""):
        print(json.dumps([status, reason]), file=self.out, flush=True)

    def startTest(self, test):
        super().startTest(test)
        self.write("start", ".".join(test.id().split(".")[-2:]))

    def addSuccess(self, test):
        self.write("passed")

    def addSkip(self, test, reason):
        self.write("skipped", reason)

    def addExpectedFailure(self, test, err):
        self.write("xfailed")

    def addUnexpectedSuccess(self, test):
        self.write("failed", "Unexpected success")

    def addError(self, test, err):
        # Test framework wraps exceptions to print a sample, the first one is the reason
        error = err[1]
        while error.__cause__ is not None:
            error = error.__cause__
        self.write("failed", f"{type(error).__name__}: {error}"[:2000])

    addFailure = addError

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self.addError(test, err)


def worker(file, names_path, out_path):
    names = json.loads(Path(names_path).read_text()) if names_path else None
    tests = load_tests(file)
    with open(out_path, "w") as out:
        if names is None:
            json.dump(list(tests), out)
            return
        report = Report(out)
        unittest.TestSuite(tests[n] for n in names).run(report)


# ---- Main process


def start_worker(file, names_path, out_path, log):
    env = {**os.environ, "PYTORCH_TESTING_DEVICE_ONLY_FOR": "xpu"}
    command = [sys.executable, __file__, "--worker", file, str(names_path or ""), str(out_path)]
    return subprocess.Popen(command, cwd=TEST_DIR, env=env, stdout=log, stderr=log)


def discover(file, patterns):
    with tempfile.TemporaryDirectory() as tmp, open(f"{tmp}/log", "w+") as log:
        code = start_worker(file, None, f"{tmp}/out", log).wait()
        if code != 0:
            log.seek(0)
            sys.exit(f"Can't load {file}:\n{log.read()}")
        names = json.loads(Path(f"{tmp}/out").read_text())
    names = [n for n in names if "xpu" in n.lower()]
    return [n for n in names if not patterns or any(fnmatch.fnmatchcase(n, f"*{p}*") for p in patterns)]


def run_chunk(file, names, timeout):
    """Returns {name: (status, reason)}, restarts after a test which kills the process."""
    results = {}
    while names:
        with tempfile.TemporaryDirectory() as tmp, open(f"{tmp}/log", "w+") as log:
            Path(f"{tmp}/names").write_text(json.dumps(names))
            process = start_worker(file, f"{tmp}/names", f"{tmp}/out", log)
            size, changed, hung = 0, time.time(), False
            while process.poll() is None:
                time.sleep(0.5)
                new_size = os.path.getsize(f"{tmp}/out") if os.path.exists(f"{tmp}/out") else 0
                if new_size != size:
                    size, changed = new_size, time.time()
                elif time.time() - changed > timeout:
                    hung = True
                    process.kill()
                    process.wait()
            current = None
            lines = Path(f"{tmp}/out").read_text().splitlines() if os.path.exists(f"{tmp}/out") else []
            for status, reason in map(json.loads, lines):
                if status == "start":
                    current = reason
                elif current is not None and results.get(current, ("",))[0] != "failed":
                    results[current] = (status, reason)
            if process.returncode != 0:
                log.seek(0)
                last = current if current is not None and current not in results else None
                tail = log.read()[-1500:]
                reason = f"No result in {timeout} s" if hung else f"Exit code {process.returncode}: {tail}"
                blamed = last or next((n for n in names if n not in results), None)
                if blamed is not None:
                    results[blamed] = ("hung" if hung else "crashed", reason)
        left = [n for n in names if n not in results]
        if process.returncode == 0:
            results.update({n: ("skipped", "Skipped by the class") for n in left})
            break
        names = left
    return results


def summarize(reason):
    if m := re.search(r"Could not run '([^']+)'", reason):
        return f"no operator {m[1]}"
    line = next((x for x in reason.splitlines() if x.strip()), "")
    return re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?(e[-+]?\d+)?", "N", line)[:150]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="test files relative to the test folder of PyTorch")
    parser.add_argument("-k", action="append", help="run only tests with this text or pattern in the name")
    parser.add_argument("-o", "--output", type=Path, required=True, help="folder for results")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 4))
    parser.add_argument("-t", "--timeout", type=int, default=300, help="seconds for a test, %(default)s by default")
    parser.add_argument("-n", "--top", type=int, default=15, help="number of failure reasons to print")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    begin = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        found = dict(zip(args.files, pool.map(lambda f: discover(f, args.k), args.files), strict=True))
        futures = {}
        for file, names in found.items():
            # Neighbours are usually variants of a test which use the same kernels: keep them together
            step = max(10, min(200, len(names) // args.jobs + 1))
            for i in range(0, len(names), step):
                futures[pool.submit(run_chunk, file, names[i : i + step], args.timeout)] = file
        results = collections.defaultdict(dict)
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]].update(future.result())

    for file, tests in found.items():
        counts = collections.Counter(status for status, _ in results[file].values())
        print(f"{file}: {len(tests)} tests, " + ", ".join(f"{n} {s}" for s, n in counts.most_common()))
        with open(args.output / (file.replace("/", "_") + ".jsonl"), "w") as out:
            for name in tests:
                status, reason = results[file][name]
                print(json.dumps({"file": file, "name": name, "status": status, "reason": reason}), file=out)
        bad = [(n, s, r) for n, (s, r) in results[file].items() if s in ("failed", "crashed", "hung")]
        for (status, reason), n in collections.Counter((s, summarize(r)) for _, s, r in bad).most_common(args.top):
            print(f"  {n:5} {status}: {reason}")
    print(f"{time.time() - begin:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
