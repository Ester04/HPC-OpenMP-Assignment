#!/usr/bin/env python3
"""Collect unprofiled timings and Jetson telemetry; summarize repetitions."""

import csv
import math
import os
import re
import statistics
import sys


IDENTITY = ["dataset", "n", "variant", "block_x", "block_y", "repetition"]
METRICS = ["host_kernel_ms", "host_total_ms", "gpu_event_ms",
           "gpu_freq_mhz", "gpu_temp_c", "gpu_power_mw"]
FIELDS = IDENTITY + METRICS + ["telemetry_samples", "gpu_freq_samples",
                                "gpu_temp_samples", "gpu_power_samples",
                                "gpu_power_source", "timing_log", "telemetry_log"]


def median_or_empty(values):
    return statistics.median(values) if values else ""


def read_telemetry(path):
    frequencies, temperatures, powers = [], [], []
    sources = set()
    samples = 0
    with open(path, encoding="utf-8", errors="replace") as source:
        for line in source:
            if not re.search(r"\bGR3D_FREQ\b|\bGPU@|\b(?:POM_5V_GPU|VDD_GPU)\b", line):
                continue
            samples += 1
            frequency = re.search(r"\bGR3D_FREQ\s+\d+%@(\d+)\b", line)
            temperature = re.search(r"\bGPU@(-?\d+(?:\.\d+)?)C\b", line, re.I)
            power = re.search(r"\b(POM_5V_GPU|VDD_GPU)\s+(\d+)(?:/\d+)?\b", line)
            if frequency:
                frequencies.append(float(frequency.group(1)))
            if temperature:
                temperatures.append(float(temperature.group(1)))
            if power:
                sources.add(power.group(1))
                powers.append(float(power.group(2)))
    if len(sources) > 1:
        raise ValueError("Piu' sensori GPU di potenza nel medesimo log: " +
                         ", ".join(sorted(sources)))
    return {
        "gpu_freq_mhz": median_or_empty(frequencies),
        "gpu_temp_c": median_or_empty(temperatures),
        "gpu_power_mw": median_or_empty(powers),
        "telemetry_samples": samples,
        "gpu_freq_samples": len(frequencies),
        "gpu_temp_samples": len(temperatures),
        "gpu_power_samples": len(powers),
        "gpu_power_source": next(iter(sources), ""),
    }


def record(args):
    if len(args) != 10:
        raise ValueError("Argomenti record non validi")
    output, dataset, n, variant, block_x, block_y, repetition, log, telemetry, enabled = args
    with open(log, encoding="utf-8") as source:
        lines = [line.strip().split(",") for line in source if line.startswith("TIMING,")]
    if len(lines) != 1 or len(lines[0]) != 4:
        raise ValueError("Riga TIMING mancante o non valida in " + log)
    times = [float(value) for value in lines[0][1:]]
    if any(not math.isfinite(value) or value < 0 for value in times):
        raise ValueError("Tempo non valido in " + log)
    row = dict(zip(IDENTITY, [dataset, n, variant, block_x, block_y, repetition]))
    row.update(dict(zip(METRICS[:3], times)))
    if enabled == "1":
        row.update(read_telemetry(telemetry))
        missing = [key for key in METRICS[3:] if row[key] == ""]
        if missing:
            print("Telemetria mancante per {}: {}; vedere {}".format(
                os.path.basename(log), ", ".join(missing), telemetry), file=sys.stderr)
        row["telemetry_log"] = telemetry
    else:
        row.update({"telemetry_samples": 0, "gpu_freq_samples": 0,
                    "gpu_temp_samples": 0, "gpu_power_samples": 0})
    row["timing_log"] = log
    path = os.path.join(output, "timings.csv")
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def summarize(output):
    with open(os.path.join(output, "timings.csv"), newline="") as source:
        timings = list(csv.DictReader(source))
    with open(os.path.join(output, "results.csv"), newline="") as source:
        activities = list(csv.DictReader(source))

    profiled = {}
    for row in activities:
        key = tuple(row[name] for name in IDENTITY)
        if row["exit_status"] != "0":
            raise ValueError("Profilazione non valida: " + str(key))
        if not row["kernel"].startswith("[CUDA memcpy"):
            profiled[key] = profiled.get(key, 0.0) + float(row["total_ms"])

    groups = {}
    for row in timings:
        key = tuple(row[name] for name in IDENTITY)
        if key not in profiled:
            raise ValueError("Kernel NVProf mancanti per " + str(key))
        row["nvprof_kernel_ms"] = profiled.pop(key)
        groups.setdefault(key[:-1], []).append(row)
    if profiled:
        raise ValueError("Profilazioni senza misura temporale corrispondente")

    metrics = METRICS[:3] + ["nvprof_kernel_ms"] + METRICS[3:]
    fields = IDENTITY[:-1] + ["repetitions", "gpu_power_source"]
    for metric in metrics:
        fields.extend([metric + "_n", metric + "_median", metric + "_mad",
                       metric + "_min", metric + "_max"])
    with open(os.path.join(output, "summary.csv"), "w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for key, rows in groups.items():
            sources = {row["gpu_power_source"] for row in rows if row["gpu_power_source"]}
            if len(sources) > 1:
                raise ValueError("Sensori GPU di potenza diversi per " + str(key))
            summary = dict(zip(IDENTITY[:-1], key))
            summary.update({"repetitions": len(rows),
                            "gpu_power_source": next(iter(sources), "")})
            for metric in metrics:
                values = [float(row[metric]) for row in rows if row[metric] != ""]
                summary[metric + "_n"] = len(values)
                if values:
                    med = statistics.median(values)
                    summary.update({metric + "_median": med,
                                    metric + "_mad": statistics.median(
                                        abs(value - med) for value in values),
                                    metric + "_min": min(values),
                                    metric + "_max": max(values)})
            writer.writerow(summary)


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 2 and sys.argv[1] == "record":
            record(sys.argv[2:])
        elif len(sys.argv) == 3 and sys.argv[1] == "summarize":
            summarize(sys.argv[2])
        else:
            raise ValueError("Uso: cuda_bench_stats.py record ... | summarize output_dir")
    except (OSError, ValueError, KeyError) as error:
        print("Errore statistiche benchmark: {}".format(error), file=sys.stderr)
        sys.exit(1)
