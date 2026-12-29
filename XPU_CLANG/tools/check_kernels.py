"""Compiles kernels of the PyTorch build for the GPU ahead of time with ocloc.

Finds kernels which GPU driver can't compile without running each of them. Works
on object files in the build directory, so run it after the build, for example:

    python check_kernels.py FillKernel ReduceSumProdKernels
"""
import argparse
import concurrent.futures
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OBJECTS = ROOT / "build" / "caffe2" / "aten_xpu"
SPIRV_MAGIC = 0x07230203
HEADER_SIZE = 20


def device_images(data):
    """Yields SPIR-V modules, which are embedded to an object file one after another."""
    start = data.find(struct.pack("<I", SPIRV_MAGIC))
    while start >= 0:
        end = start + HEADER_SIZE
        while end + 4 <= len(data):
            word = struct.unpack_from("<I", data, end)[0]
            size = 4 * (word >> 16)
            if word == SPIRV_MAGIC or size == 0 or end + size > len(data):
                break
            end += size
        yield data[start:end]
        start = data.find(struct.pack("<I", SPIRV_MAGIC), end)


def compile_image(path, device):
    command = ["ocloc", "compile", "-spirv_input", "-file", path, "-device", device]
    command += ["-output", path.with_suffix(".bin"), "-output_no_suffix"]
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return "timeout"
    return None if p.returncode == 0 else p.stdout + p.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kernels", nargs="*", help="names of source files without extension, all by default")
    parser.add_argument("-d", "--device", default="pvc", help="device name for ocloc, %(default)s by default")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    args = parser.parse_args()

    objects = {re.sub(r".*_gen_[0-9a-f]+_|\.cpp\.o$", "", p.name): p for p in OBJECTS.rglob("*_gen_*.cpp.o")}
    names = args.kernels or sorted(objects)
    if not names or not objects.keys() >= set(names):
        sys.exit(f"no object files in {OBJECTS}: {sorted(set(names) - objects.keys()) or 'all'}")

    failed = images = 0
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {}
        for name in names:
            count = 0
            for count, image in enumerate(device_images(objects[name].read_bytes()), 1):
                path = Path(tmp) / f"{name}_{count}.spv"
                path.write_bytes(image)
                futures[pool.submit(compile_image, path, args.device)] = path.stem
            print(f"{name}: {count} device images", flush=True)
            images += count
        for future in concurrent.futures.as_completed(futures):
            if error := future.result():
                failed += 1
                print(f"FAILED: {futures[future]}\n{error}", flush=True)
    print(f"{images} device images, {failed} failed")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
