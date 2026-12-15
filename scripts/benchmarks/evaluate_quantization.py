#!/usr/bin/env python3
"""Compare matching SEM raw and quantized snapshots for TP3.

Run the same simulation with the same snapshot cadence in separate directories.
For the reference, use --outputs snapshots --is-snapshots. For each compressed
run, use --outputs snapshots --quantize-bits 8 or 16, optionally with --rle.
Pass the two snapshot directories (each containing mesh.bin) to this script:

    python3 scripts/benchmarks/evaluate_quantization.py raw quantized --dt 0.001 > errors.csv

The CSV lists field errors, original and reconstructed TP2 statistics, and
payload file sizes including headers. Count mesh.bin once per run in the storage
comparison. Use metrics.json from separate runs without snapshots, with raw
snapshots, and with each compression setting for the timing comparison. The
quantizer runs on the CPU, including when the solver uses CUDA. Repeat on S, M
and L, keeping simulator settings, hardware and output cadence fixed.
"""

import argparse
import csv
import filecmp
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analyze import pressure_statistics
from scripts.snapshot_io import load_snapshot


def snapshots_by_step(directory, extension):
    paths = {}
    for path in directory.glob(f"snapshot_*.{extension}"):
        suffix = path.stem.removeprefix("snapshot_")
        if not path.is_file() or not suffix.isascii() or not suffix.isdecimal():
            continue
        step = int(suffix)
        if step in paths:
            raise ValueError(f"Duplicate snapshot index {step} in {directory}")
        paths[step] = path
    return paths


def compare_fields(original, reconstructed):
    raw_stats = pressure_statistics(original)
    rebuilt_stats = pressure_statistics(reconstructed)
    amplitude = raw_stats["maximum_absolute_pressure"]
    error = np.subtract(reconstructed, original, dtype=np.float64)
    np.abs(error, out=error)
    max_error = float(np.max(error))
    np.square(error, out=error)
    rmse = math.sqrt(float(np.mean(error)))
    # A zero field reconstructed exactly has zero error. Other zero-denominator
    # cases remain undefined, represented by empty cells in the CSV.
    values = {
        "rmse": rmse,
        "maximum_absolute_error": max_error,
        "normalized_rmse": rmse / amplitude if amplitude else (0.0 if rmse == 0 else None),
        "normalized_maximum_absolute_error": (
            max_error / amplitude if amplitude else (0.0 if max_error == 0 else None)
        ),
    }
    for statistic, raw in raw_stats.items():
        rebuilt = rebuilt_stats[statistic]
        values[f"original_{statistic}"] = raw
        values[f"reconstructed_{statistic}"] = rebuilt
        values[f"absolute_difference_{statistic}"] = abs(rebuilt - raw)
    return values


def compare_snapshots(raw_directory, quantized_directory, dt):
    raw_mesh = raw_directory / "mesh.bin"
    quantized_mesh = quantized_directory / "mesh.bin"
    mesh_bytes = raw_mesh.stat().st_size
    if mesh_bytes == 0 or mesh_bytes % 12 or not filecmp.cmp(raw_mesh, quantized_mesh, shallow=False):
        raise ValueError("The two runs must use the same nonempty mesh and node order")
    node_count = mesh_bytes // 12
    raw_paths = snapshots_by_step(raw_directory, "bin")
    compressed_paths = snapshots_by_step(quantized_directory, "qbin")
    if not raw_paths or raw_paths.keys() != compressed_paths.keys():
        raise ValueError("Both runs must contain the same nonempty set of snapshot steps")

    for step in sorted(raw_paths):
        raw_path, compressed_path = raw_paths[step], compressed_paths[step]
        time = (step + 1) * dt
        if not math.isfinite(time):
            raise ValueError(f"Nonfinite snapshot time: {raw_path}")
        raw = load_snapshot(raw_path, node_count)
        rebuilt = load_snapshot(compressed_path, node_count)
        raw_bytes = raw_path.stat().st_size
        compressed_bytes = compressed_path.stat().st_size
        yield {
            "timestep_index": step,
            "time_seconds": time,
            "node_count": node_count,
            "raw_snapshot_bytes": raw_bytes,
            "quantized_snapshot_bytes": compressed_bytes,
            "compression_ratio": raw_bytes / compressed_bytes,
            **compare_fields(raw, rebuilt),
        }
        del raw, rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_directory", type=Path, help="directory of raw .bin snapshots")
    parser.add_argument("quantized_directory", type=Path, help="directory of .qbin snapshots")
    parser.add_argument("--dt", type=float, required=True, help="actual simulation timestep in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.dt) or args.dt <= 0:
        parser.error("--dt must be finite and positive")

    try:
        writer = None
        for row in compare_snapshots(args.raw_directory, args.quantized_directory, args.dt):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
