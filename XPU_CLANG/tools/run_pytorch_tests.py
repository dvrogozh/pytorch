"""Runs official PyTorch tests on XPU in parallel and groups failures by reason.

    python run_pytorch_tests.py -o results test_reductions.py test_ops.py -k compare_cpu
    python run_pytorch_tests.py -o results --all -t 1500
    python run_pytorch_tests.py -o results --summary

Unlike the test runner of PyTorch, continues after a crash or a hang of a test.
Results are stored as a line of JSON for each test: file, name, status, reason.
They are written while tests run, so an interrupted run keeps what is done.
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
import threading
import time
import unittest
from pathlib import Path


TEST_DIR = Path(__file__).resolve().parents[2] / "test"

# Files without any of these do not define tests for XPU, loading them takes minutes
XPU_FILE = re.compile(r"xpu|xccl|instantiate_device_type_tests|GPU_TYPE", re.IGNORECASE)

# Skipped tests which would run if the build or the environment had the missing component.
# All other skipped tests are not applicable to XPU.
FLASH_ATTENTION = "XPU Flash Attention is not supported"
MISSING = re.compile(
    r"triton|torchcomms|xccl|scipy|pyzes|requires gpu$|requires xpu$|libaoti_custom_ops|require onednn", re.IGNORECASE
)
NOT_APPLICABLE = re.compile(r"Triton CUDA backend|can't use Triton only|TMA support", re.IGNORECASE)


# ---- Worker: runs in a process of its own, reports to a file


def load_tests(file):
    path = TEST_DIR / file
    sys.path[:0] = [str(path.parent), str(TEST_DIR)]
    sys.argv = [str(path)]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    if path.stem == "test_xpu_expandable_segments":
        # The file does this only if it is run as a script
        torch = importlib.import_module("torch")
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        module.TestXpu.expandable_segments = True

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


STOP = threading.Event()


def start_worker(file, names_path, out_path, log):
    env = {**os.environ, "PYTORCH_TESTING_DEVICE_ONLY_FOR": "xpu"}
    command = [sys.executable, __file__, "--worker", file, str(names_path or ""), str(out_path)]
    return subprocess.Popen(command, cwd=TEST_DIR, env=env, stdout=log, stderr=log)


def discover(file, patterns):
    with tempfile.TemporaryDirectory() as tmp, open(f"{tmp}/log", "w+") as log:
        process = start_worker(file, None, f"{tmp}/out", log)
        try:
            process.wait(300)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        # Some files exit on import with code 0 if they have nothing to run
        if process.returncode != 0 or not os.path.exists(f"{tmp}/out"):
            log.seek(0)
            return None, log.read().strip()
        names = json.loads(Path(f"{tmp}/out").read_text())
    names = [n for n in names if re.search("xpu|xccl", n, re.IGNORECASE)]
    patterns = [f"*{p.lower()}*" for p in patterns or [""]]
    return [n for n in names if any(fnmatch.fnmatchcase(n.lower(), p) for p in patterns)], ""


def find_files():
    files = sorted(TEST_DIR.rglob("test_*.py"))
    return [str(f.relative_to(TEST_DIR)) for f in files if XPU_FILE.search(f.read_text(errors="replace"))]


def run_chunk(file, names, timeout):
    """Returns {name: (status, reason)}, restarts after a test which kills the process."""
    results = {}
    while names and not STOP.is_set():
        with tempfile.TemporaryDirectory() as tmp, open(f"{tmp}/log", "w+") as log:
            Path(f"{tmp}/names").write_text(json.dumps(names))
            process = start_worker(file, f"{tmp}/names", f"{tmp}/out", log)
            size, changed, hung = 0, time.time(), False
            while process.poll() is None:
                time.sleep(0.5)
                if STOP.is_set():
                    process.kill()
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


def print_summary(output):
    """Prints how many of the tests which can run on XPU were executed and passed."""
    groups = collections.defaultdict(collections.Counter)
    for path in output.glob("*.jsonl"):
        for test in map(json.loads, path.read_text().splitlines()):
            status, reason = test["status"], test["reason"]
            if status == "skipped" and FLASH_ATTENTION in reason:
                status = "flash attention"
            elif status == "skipped" and MISSING.search(reason) and not NOT_APPLICABLE.search(reason):
                status = "missing"
            folder = test["file"].partition("/")[0] if "/" in test["file"] else "."
            groups[folder][status] += 1
    total = sum(groups.values(), collections.Counter())
    print(f"{'folder':16}{'defined':>9}{'can run':>9}{'executed':>9}{'passed':>9}{'failed':>9}")
    for name, c in [*sorted(groups.items()), ("total", total)]:
        failed = c["failed"] + c["crashed"] + c["hung"]
        executed = c["passed"] + c["xfailed"] + failed
        row = (c.total(), executed + c["missing"], executed, c["passed"], failed)
        print(f"{name:16}" + "".join(f"{n:9}" for n in row))
    print(f"Skipped for flash attention, not included in tests which can run: {total['flash attention']}")


def write_results(path, file, results):
    with open(path, "a") as out:
        for name, (status, reason) in results.items():
            print(json.dumps({"file": file, "name": name, "status": status, "reason": reason}), file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="test files relative to the test folder of PyTorch")
    parser.add_argument("--all", action="store_true", help="run all files which have tests for XPU")
    parser.add_argument("--summary", action="store_true", help="only print numbers of tests from the output folder")
    parser.add_argument("-k", action="append", help="run tests with this text or pattern in the name, ignores case")
    parser.add_argument("-o", "--output", type=Path, required=True, help="folder for results")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 4))
    parser.add_argument("-t", "--timeout", type=int, default=300, help="seconds for a test, %(default)s by default")
    parser.add_argument("-n", "--top", type=int, default=15, help="number of failure reasons to print")
    args = parser.parse_args()
    if args.summary:
        print_summary(args.output)
        return
    if bool(args.files) == args.all:
        parser.error("specify either files or --all")
    args.output.mkdir(parents=True, exist_ok=True)
    files = find_files() if args.all else args.files

    begin = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        found = {}
        for file, (names, error) in zip(files, pool.map(lambda f: discover(f, args.k), files), strict=True):
            if names is None and not args.all:
                sys.exit(f"Can't load {file}:\n{error}")
            if names is None:
                print(f"Not loaded: {file}: {error.splitlines()[-1][:150] if error else 'no output'}")
            elif names or not args.all:
                found[file] = names
        paths = {file: args.output / (file.replace("/", "_") + ".jsonl") for file in found}
        for path in paths.values():
            path.unlink(missing_ok=True)
        print(f"{sum(map(len, found.values()))} tests in {len(found)} files", flush=True)
        futures = {}
        for file, names in found.items():
            # Neighbours are usually variants of a test which use the same kernels: keep them together
            step = max(10, min(200, len(names) // args.jobs + 1))
            for i in range(0, len(names), step):
                futures[pool.submit(run_chunk, file, names[i : i + step], args.timeout)] = file
        results = collections.defaultdict(dict)
        try:
            for future in concurrent.futures.as_completed(futures):
                file = futures[future]
                results[file].update(future.result())
                write_results(paths[file], file, future.result())
        except KeyboardInterrupt:
            STOP.set()
            pool.shutdown(cancel_futures=True)
            print_summary(args.output)
            sys.exit("Interrupted, the numbers above are not complete")

    for file, tests in found.items():
        counts = collections.Counter(status for status, _ in results[file].values())
        print(f"{file}: {len(tests)} tests, " + ", ".join(f"{n} {s}" for s, n in counts.most_common()))
        bad = [(n, s, r) for n, (s, r) in results[file].items() if s in ("failed", "crashed", "hung")]
        for (status, reason), n in collections.Counter((s, summarize(r)) for _, s, r in bad).most_common(args.top):
            print(f"  {n:5} {status}: {reason}")
    print_summary(args.output)
    print(f"{time.time() - begin:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*sys.argv[2:])
    else:
        main()
