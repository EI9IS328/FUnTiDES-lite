#!/usr/bin/env python3
"""TP3 part 1: cost of the in-situ PPM slice output, text (P3) versus binary (P6).

Usage, from the repository root, once build/bin/semproxy is built:
  python3 scripts/benchmarks/compare_ppm_formats.py [--sizes 20 60] [--reps 5]
          [--interval 20] [--timemax 1.5] [--out benchmarks/results/tp3-ppm]
Defaults (sizes S and M, repetitions, order, domain, dt, timemax, snapshot interval)
are read from scripts/benchmarks/config.json; every option above overrides it.

For each mesh size it runs three settings, with the repetitions alternating the order:
  none  no output (baseline)
  p6    --is-slices --ppm-format p6
  p3    --is-slices --ppm-format p3
The slice image is built identically in both formats, so the difference between p3
and p6 isolates the cost of the format itself. Slices are deleted after each run;
metrics.json is kept. Writes summary.csv and prints a table (median over repetitions).
"""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "scripts/benchmarks/config.json").read_text())
PARAMS = CONFIG["parameters"]
SETTINGS = {"none": [], "p6": ["--is-slices", "--ppm-format", "p6"],
            "p3": ["--is-slices", "--ppm-format", "p3"]}


def run_once(exe, size, setting, directory, args):
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    command = [str(exe), "--ex", str(size), "--ey", str(size), "--ez", str(size),
               "--order", str(PARAMS["order"]), "--lx", str(PARAMS["lx"]),
               "--ly", str(PARAMS["ly"]), "--lz", str(PARAMS["lz"]),
               "--timemax", str(args.timemax), "--dt", str(args.dt),
               "--slice-plane", "xy", "--snap-time-interval", str(args.interval),
               "--snap-folder", "slices", *SETTINGS[setting]]
    with open(directory / "log.txt", "w") as log:
        subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
    sim = json.loads((directory / "metrics.json").read_text())["simulation"]
    shutil.rmtree(directory / "slices", ignore_errors=True)
    return {key: sim[key] for key in ("total_seconds", "compute_seconds",
                                      "snapshot_write_seconds", "snapshot_mb")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exe", type=Path, default=ROOT / "build/bin/semproxy")
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[CONFIG["sizes"]["S"], CONFIG["sizes"]["M"]],
                        help="elements per side (default: sizes S and M of config.json)")
    parser.add_argument("--reps", type=int, default=CONFIG["repetitions"])
    parser.add_argument("--interval", type=int, default=PARAMS["snap-time-interval"],
                        help="steps between images")
    parser.add_argument("--timemax", type=float, default=PARAMS["timemax"])
    parser.add_argument("--dt", type=float, default=PARAMS["dt"])
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/tp3-ppm")
    args = parser.parse_args()
    if not args.exe.exists():
        sys.exit(f"Missing executable: {args.exe}")

    results = {}
    for size in args.sizes:
        for rep in range(1, args.reps + 1):
            order = list(SETTINGS) if rep % 2 else list(SETTINGS)[::-1]
            for setting in order:
                print(f"size={size} setting={setting} rep={rep}", flush=True)
                directory = args.out / str(size) / setting / f"run{rep}"
                results.setdefault((size, setting), []).append(
                    run_once(args.exe, size, setting, directory, args))

    rows = []
    for size in args.sizes:
        med = {s: {k: statistics.median(r[k] for r in results[(size, s)])
                   for k in results[(size, s)][0]} for s in SETTINGS}
        for setting, m in med.items():
            rows.append({
                "size": size, "setting": setting,
                "total_s": m["total_seconds"], "compute_s": m["compute_seconds"],
                "write_s": m["snapshot_write_seconds"], "data_mb": m["snapshot_mb"],
                "overhead_pct": 100 * (m["total_seconds"] / med["none"]["total_seconds"] - 1),
                "write_ratio_vs_p6": (m["snapshot_write_seconds"] / med["p6"]["snapshot_write_seconds"]
                                      if setting != "none" else ""),
                "size_ratio_vs_p6": (m["snapshot_mb"] / med["p6"]["snapshot_mb"]
                                     if setting != "none" else ""),
            })
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    num = lambda x, p=2: f"{x:.{p}f}" if isinstance(x, float) else str(x)
    fmt = "{:>5} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10}"
    print(fmt.format("size", "setting", "total_s", "compute", "write_s", "data_MB",
                     "overhd%", "write/p6", "size/p6"))
    for r in rows:
        print(fmt.format(r["size"], r["setting"], num(r["total_s"]), num(r["compute_s"]),
                         num(r["write_s"], 3), num(r["data_mb"]), num(r["overhead_pct"], 1),
                         num(r["write_ratio_vs_p6"]), num(r["size_ratio_vs_p6"])))
    print(f"-> {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
