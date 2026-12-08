import csv
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("cuda_bench_stats", HERE / "cuda_bench_stats.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class BenchmarkTests(unittest.TestCase):
    def test_tegrastats_missing_sensors_and_gpu_rail(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "tegrastats.log"
            log.write_text(
                "RAM 300/400 GR3D_FREQ 90%@921 GPU@42C POM_5V_GPU 1000/900\n"
                "RAM 300/400 GR3D_FREQ 80%@768 GPU@44C POM_5V_GPU 1200/950\n"
                "GR3D_FREQ 0% CPU@39C VDD_CPU_GPU_CV 3000/3000\n"
            )
            result = stats.read_telemetry(str(log))
            self.assertEqual(result["gpu_freq_mhz"], 844.5)
            self.assertEqual(result["gpu_temp_c"], 43)
            self.assertEqual(result["gpu_power_mw"], 1100)
            self.assertEqual(result["gpu_power_source"], "POM_5V_GPU")
            self.assertEqual(result["telemetry_samples"], 3)
            log.write_text("GR3D_FREQ 0% CPU@39C VDD_CPU_GPU_CV 3000/3000\n")
            result = stats.read_telemetry(str(log))
            self.assertEqual(result["gpu_freq_mhz"], "")
            self.assertEqual(result["gpu_temp_c"], "")
            self.assertEqual(result["gpu_power_mw"], "")

    def test_rejects_mixed_power_rails(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "tegrastats.log"
            log.write_text("POM_5V_GPU 1000/900\nVDD_GPU 900/800\n")
            with self.assertRaises(ValueError):
                stats.read_telemetry(str(log))

    def test_summary_dispersion_and_missing_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for repetition, value in enumerate((1, 2, 10), 1):
                timing = root / "timing.log"
                timing.write_text("TIMING,{0},{0},{0}\n".format(value))
                telemetry = root / "telemetry.log"
                telemetry.write_text(
                    "GR3D_FREQ 90%@{0} GPU@40C POM_5V_GPU 1000/900\n".format(
                        value * 100) if repetition != 2 else "GR3D_FREQ 0%\n")
                stats.record([directory, "MINI", "32", "1d_block", "128", "NA",
                              str(repetition), str(timing), str(telemetry), "1"])
            with (root / "results.csv").open("w", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=stats.IDENTITY +
                                        ["kernel", "total_ms", "exit_status"])
                writer.writeheader()
                for repetition, value in enumerate((1, 2, 10), 1):
                    writer.writerow(dict(zip(
                        writer.fieldnames, ["MINI", "32", "1d_block", "128",
                                            "NA", str(repetition), "update",
                                            str(value), "0"])))
            stats.summarize(directory)
            with (root / "summary.csv").open(newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(float(row["host_kernel_ms_median"]), 2)
            self.assertEqual(float(row["host_kernel_ms_mad"]), 1)
            self.assertEqual(float(row["host_kernel_ms_min"]), 1)
            self.assertEqual(float(row["host_kernel_ms_max"]), 10)
            self.assertEqual(row["gpu_freq_mhz_n"], "2")
            self.assertEqual(float(row["gpu_freq_mhz_median"]), 550)
            self.assertEqual(float(row["gpu_freq_mhz_mad"]), 450)
            self.assertEqual(row["gpu_power_source"], "POM_5V_GPU")

    def test_sweep_passes_all_block_sizes_and_summarizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def executable(name, content):
                path = root / name
                path.write_text("#!/bin/sh\nset -eu\n" + content)
                path.chmod(0o755)
                return path

            binary = executable("fake_binary", """
if [ "${MOCK_DELAY:-0}" = "1" ]; then sleep 0.05; fi
echo "$*" >> "$TRACE"
echo "TIMING,1.000000,2.000000,0.500000"
""")
            nvcc = executable("nvcc", """
if [ "$1" = "--version" ]; then echo "fake nvcc"; exit; fi
while [ "$1" != "-o" ]; do shift; done
cp "$FAKE_BINARY" "$2"
""")
            cc = executable("cc", 'echo "#define N 32"\n')
            nvprof = executable("nvprof", """
if [ "$1" = "--version" ]; then echo "fake nvprof"; exit; fi
shift 4
report=$1
shift
printf '"GPU activities",75,0.400,2,0.2,0.1,0.3,"update(double*)"
"GPU activities",25,0.200,2,0.1,0.1,0.1,"normalize_row(double*)"
"GPU activities",1,0.100,1,0.1,0.1,0.1,"[CUDA memcpy HtoD]"\\n' > "$report"
exec "$@"
""")
            tegrastats = executable("tegrastats", """
echo "GR3D_FREQ 90%@921 GPU@42C POM_5V_GPU 1000/900"
exec sleep 10
""")
            env = os.environ.copy()
            env.update({"NVCC": str(nvcc), "NVPROF": str(nvprof),
                        "CC": str(cc), "FAKE_BINARY": str(binary),
                        "TRACE": str(root / "trace"), "USE_SUDO": "0",
                        "TELEMETRY": "0"})
            output = root / "results"
            result = subprocess.run(
                ["bash", str(HERE / "cuda_bench.sh"), str(output), "1"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (output / "summary.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 5 * (3 * 4 + 5))
            self.assertEqual({row["block_x"] for row in rows if row["variant"] != "2d"},
                             {"128", "256", "512", "1024"})
            self.assertEqual({row["variant"] for row in rows},
                             {"1d_thread", "1d_block", "1d_fused", "2d"})
            self.assertEqual({(row["block_x"], row["block_y"])
                              for row in rows if row["variant"] == "2d"},
                             {("16", "16"), ("32", "8"), ("32", "16"),
                              ("32", "32"), ("64", "16")})
            for row in rows:
                self.assertAlmostEqual(float(row["nvprof_kernel_ms_median"]), 0.6)
                self.assertEqual(float(row["host_kernel_ms_median"]), 1.0)
                self.assertEqual(float(row["host_total_ms_median"]), 2.0)
                self.assertEqual(float(row["gpu_event_ms_median"]), 0.5)
                self.assertEqual(row["gpu_power_mw_n"], "0")
            invocations = (root / "trace").read_text().splitlines()
            self.assertEqual(len(invocations), 170)
            for size in (128, 256, 512, 1024):
                self.assertEqual(sum(line.endswith(" " + str(size))
                                     for line in invocations), 30)
            env.update({"TELEMETRY": "1", "TEGRASTATS": str(tegrastats),
                        "MOCK_DELAY": "1"})
            output = root / "telemetry_results"
            result = subprocess.run(
                ["bash", str(HERE / "cuda_bench.sh"), str(output), "1"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (output / "summary.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            measured = [row for row in rows if row["gpu_power_mw_n"] == "1"]
            self.assertTrue(measured)
            for row in measured:
                self.assertEqual(float(row["gpu_freq_mhz_median"]), 921)
                self.assertEqual(float(row["gpu_temp_c_median"]), 42)
                self.assertEqual(float(row["gpu_power_mw_median"]), 1000)
                self.assertEqual(row["gpu_power_source"], "POM_5V_GPU")


if __name__ == "__main__":
    unittest.main()
