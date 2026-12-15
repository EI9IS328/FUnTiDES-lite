#!/usr/bin/env python3
"""Summarize the TP3 RLE campaign (median over repetitions).

Usage: python3 scripts/benchmarks/summarize_tp3_rle.py [benchmarks/results/tp3-rle]
Writes summary.csv next to the results and prints one row per size/setting:
total and compute time, overhead vs 'none', compression times, data written.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ORDER = ["none", "raw", "raw_rle", "q16", "q16_rle", "q16_adaptive",
         "q8", "q8_rle", "q8_adaptive"]


def load(run):
    m = json.loads((run / "metrics.json").read_text())
    sim, q, r = m["simulation"], m.get("quantization") or {}, m.get("rle") or {}
    return {
        "total_s": sim["total_seconds"],
        "compute_s": sim["compute_seconds"],
        "quantize_s": q.get("quantize_seconds", 0.0),
        "rle_s": q.get("rle_encode_seconds", r.get("encode_seconds", 0.0)),
        "write_s": sim["snapshot_write_seconds"] + r.get("write_seconds", 0.0),
        # Raw-RLE files are counted in the rle block, everything else in snapshot_mb.
        "data_mb": sim["snapshot_mb"] + r.get("snapshot_mb", 0.0),
    }


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/tp3-rle")
    rows = []
    for size_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
        medians = {}
        for name in ORDER:
            runs = sorted((size_dir / name).glob("run*/metrics.json"))
            if not runs:
                continue
            values = [load(r.parent) for r in runs]
            medians[name] = {k: statistics.median(v[k] for v in values) for k in values[0]}
        base = medians.get("none", {}).get("total_s")
        raw_mb = medians.get("raw", {}).get("data_mb")
        for name, v in medians.items():
            rows.append({"size": size_dir.name, "setting": name, **v,
                         "overhead_pct": 100 * (v["total_s"] / base - 1) if base else "",
                         "ratio_vs_raw": raw_mb / v["data_mb"] if raw_mb and v["data_mb"] else ""})
    if not rows:
        raise SystemExit(f"No results in {root}")
    with open(root / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fmt = "{:>5} {:>13} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>10} {:>8}"
    print(fmt.format("size", "setting", "total_s", "overhd%", "compute", "quant_s",
                     "rle_s", "write_s", "data_MB", "x_raw"))
    for r in rows:
        num = lambda x, p=2: f"{x:.{p}f}" if isinstance(x, float) else str(x)
        print(fmt.format(r["size"], r["setting"], num(r["total_s"]), num(r["overhead_pct"], 1),
                         num(r["compute_s"]), num(r["quantize_s"], 3), num(r["rle_s"], 3),
                         num(r["write_s"], 3), num(r["data_mb"]), num(r["ratio_vs_raw"], 1)))
    print(f"-> {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
