import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
LU_DIR = HERE.parent


class StreamsBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = os.environ.copy()
        self.env.update({
            "NVCC": str(self.executable("nvcc", """
if [ "$1" = "--version" ]; then echo "fake nvcc"; exit; fi
printf '%s\\n' "$*" >> "$NVCC_TRACE"
while [ "$1" != "-o" ]; do shift; done
cp "$FAKE_BINARY" "$2"
""")),
            "CC": str(self.executable("cc", """
if [ "$1" = "--version" ]; then echo "fake cc"; exit; fi
if [ "$1" = "-E" ]; then echo "#define N 32"; exit; fi
while [ "$1" != "-o" ]; do shift; done
: > "$2"
""")),
            "NVPROF": str(self.executable("nvprof", """
if [ "$1" = "--version" ]; then echo "fake nvprof"; exit; fi
shift 4
report=$1
shift
printf '"GPU activities",100,0.400,2,0.2,0.1,0.3,"update(double*)"\\n' > "$report"
exec "$@"
""")),
            "NVCC_TRACE": str(self.root / "nvcc_trace"),
            "USE_SUDO": "0",
            "TELEMETRY": "0",
        })
        self.env.pop("LU_IMPLEMENTATION", None)

    def executable(self, name, content):
        path = self.root / name
        path.write_text("#!/bin/sh\nset -eu\n" + content)
        path.chmod(0o755)
        return path

    def run_script(self, name, output):
        return subprocess.run(
            ["bash", str(HERE / name), str(output), "1"],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True,
        )

    def test_profiling_wrappers_select_source_and_produce_all_variants(self):
        self.env["FAKE_BINARY"] = str(self.executable(
            "timing_binary", 'echo "TIMING,1.000000,2.000000,0.500000"\n'))
        for implementation in ("streams", "device_pivot"):
            with self.subTest(implementation=implementation):
                output = self.root / ("profile_" + implementation)
                result = self.run_script("cuda_bench_" + implementation + ".sh", output)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(str(LU_DIR / ("lu_variants_" + implementation + ".cu")),
                              (self.root / "nvcc_trace").read_text())
                self.assertIn("Implementazione: " + implementation,
                              (output / "environment.txt").read_text())
                with (output / "summary.csv").open(newline="") as source:
                    rows = list(csv.DictReader(source))
                self.assertEqual(len(rows), 5 * (3 * 4 + 5))
                self.assertEqual({row["variant"] for row in rows},
                                 {"1d_thread", "1d_block", "1d_fused", "2d"})
                self.assertTrue(all(row["gpu_event_ms_median"] == "0.5" for row in rows))

    def test_comparison_selects_streams_and_reports_numerical_failure(self):
        self.env["FAKE_BINARY"] = str(self.executable("comparison_binary", """
echo "32,cpu_base,1,1.0,,0,0,REFERENCE"
for variant in 1d_thread 1d_block 1d_fused 2d; do
  echo "32,$variant,1,0.5,0.6,0,0,${MOCK_STATUS:-PASS}"
done
if [ "${MOCK_STATUS:-PASS}" = "FAIL" ]; then exit 1; fi
"""))
        output = self.root / "comparison"
        result = self.run_script("run_comparison_streams.sh", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "nvcc_trace").read_text().splitlines()
        self.assertEqual(len(calls), 5)
        self.assertTrue(all("-DLU_BENCH_STREAMS" in call for call in calls))
        self.assertTrue(all("-I" + str(LU_DIR) in call for call in calls))
        self.assertIn("Implementazione: streams", (output / "environment.txt").read_text())
        with (output / "summary.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual({row["variant"] for row in rows},
                         {"cpu_base", "1d_thread", "1d_block", "1d_fused", "2d"})
        self.assertTrue(all(row["status"] == "PASS"
                            for row in rows if row["variant"] != "cpu_base"))

        original = self.root / "original_comparison"
        result = self.run_script("run_comparison.sh", original)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "nvcc_trace").read_text().splitlines()[-5:]
        self.assertTrue(all("-DLU_BENCH_STREAMS" not in call for call in calls))
        self.assertIn("Implementazione: original",
                      (original / "environment.txt").read_text())

        device_pivot = self.root / "device_pivot_comparison"
        result = self.run_script("run_comparison_device_pivot.sh", device_pivot)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = (self.root / "nvcc_trace").read_text().splitlines()[-5:]
        self.assertTrue(all("-DLU_BENCH_DEVICE_PIVOT" in call for call in calls))
        self.assertIn("Implementazione: device_pivot",
                      (device_pivot / "environment.txt").read_text())
        with (device_pivot / "summary.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertTrue(all(row["status"] == "PASS"
                            for row in rows if row["variant"] != "cpu_base"))

        self.env["MOCK_STATUS"] = "FAIL"
        failed = self.root / "failed_comparison"
        result = self.run_script("run_comparison_device_pivot.sh", failed)
        self.assertNotEqual(result.returncode, 0)
        with (failed / "summary.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertTrue(all(row["status"] == "FAIL"
                            for row in rows if row["variant"] != "cpu_base"))


if __name__ == "__main__":
    unittest.main()
