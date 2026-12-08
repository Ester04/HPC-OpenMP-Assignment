# CUDA LU Benchmark

### How to run the CUDA LU benchmark:

1. Ensure that the necessary environment variables and dependencies are set up, including the CUDA toolkit and any required libraries.
2. Use the `cuda_bench.sh` script to execute the benchmark for different datasets, variants, and configurations.
3. The script will generate timing logs, telemetry logs, and profiling reports in the specified output directory.
4. After running the benchmarks, use the `cuda_bench_stats.py` script to summarize the results.
5. Check the generated CSV files for detailed performance metrics and profiling information.

The `run_comparison.sh` script is used to compare the performance of different LU implementations for the specified dataset.

### On the terminal:

Use the following command to run the benchmark `cuda_bench.sh`:
```bash
./cuda_bench.sh --dataset <dataset_name> --variant <variant_name> --output <output_directory>
```

-  Use the following script to run the benchmark with the `streams` LU implementation:
```bash
#!/usr/bin/env bash
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
LU_IMPLEMENTATION=streams exec bash "$dir/cuda_bench.sh" "$@"
```

-  Use the following script to run the benchmark with the `device_pivot` LU implementation:
```bash
#!/usr/bin/env bash
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
LU_IMPLEMENTATION=device_pivot exec bash "$dir/cuda_bench.sh" "$@"
```

---

Use the following command to run the benchmark `run_comparison.sh`:
```bash
./run_comparison.sh --dataset <dataset_name> --output <output_directory>
```

-  Use the following script to run the benchmark with the `streams` LU implementation:
```bash
#!/usr/bin/env bash
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
LU_IMPLEMENTATION=streams exec bash "$dir/run_comparison.sh" "$@"
```

-  Use the following script to run the benchmark with the `device_pivot` LU implementation:
```bash
#!/usr/bin/env bash
set -euo pipefail

dir=$(cd -- "$(dirname -- "$0")" && pwd)
LU_IMPLEMENTATION=device_pivot exec bash "$dir/run_comparison.sh" "$@"
```