import subprocess
import tempfile
from pathlib import Path

from torch.testing._internal.common_utils import instantiate_parametrized_tests, parametrize, run_tests, TestCase


HERE = Path(__file__).resolve().parent
OVERLAY = HERE.parents[1] / "c10" / "xpu" / "libsycl_compat"


class TestSycl(TestCase):
    """Builds and runs SYCL programs which test the overlay header without PyTorch."""

    @parametrize("optimize", ("O0", "O2"))
    @parametrize("name", sorted(p.stem for p in HERE.glob("sycl/*.cpp")))
    def test_program(self, name, optimize):
        with tempfile.TemporaryDirectory() as tmp:
            program = f"{tmp}/{name}"
            flags = ["-std=c++20", "-fsycl", "-fno-gpu-rdc", f"-{optimize}", f"-I{OVERLAY}"]
            build = ["clang++", *flags, str(HERE / "sycl" / f"{name}.cpp"), "-o", program]
            for command in (build, [program]):
                result = subprocess.run(command, capture_output=True, text=True, timeout=300)
                self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)


instantiate_parametrized_tests(TestSycl)

if __name__ == "__main__":
    run_tests()
