#!/usr/bin/env python3
"""TP3 quality on identical float32 fields. Run benchmark_quantization.py config.json.

One raw reference simulation per S/M/L mesh. Apply the existing Python replica
of the C++ encoder twice to each field and read the native qbin with the project
decoder. No timing conclusions or comparisons across independent solver runs.
"""

import argparse
from ctypes import c_float
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_compression import archive, simulate
from common import (CASES, environment, get_sizes, load_config, start_campaign,
                    summarize, write_csv)
from estimate_storage import sample_count, snapshot_storage_bytes
from evaluate_quantization import compare_fields
from rle_explore import quantize
from scripts.snapshot_io import load_snapshot
from scripts.visualisation.pressure_histogram import shared_edges


BITS = (8, 16)
EXTREMA = ("minimum_pressure", "maximum_pressure", "maximum_absolute_pressure")
METRICS = ("normalized_rmse", "normalized_maximum_absolute_error",
           "normalized_mean_change", "normalized_variance_change", "histogram_tv",
           *("absolute_difference_" + key for key in EXTREMA + ("mean_pressure", "pressure_variance")))


def encode(field, bits, path):
    # The C++ non-RLE header uses two bytes and two native float32 bounds.
    codes = quantize(field, bits)
    with path.open("xb") as target:
        target.write(struct.pack("=BBff", bits, 0, field.min(), field.max()))
        codes.tofile(target)


def evaluate(field, bits, path, edges, original_counts):
    encode(field, bits, path)
    rebuilt = load_snapshot(path, field.size)
    errors = compare_fields(field, rebuilt)
    # Endpoints are represented exactly with per-field min/max quantization.
    if any(errors["absolute_difference_" + key] != 0 for key in EXTREMA):
        raise ValueError(f"Extrema non préservés dans {path}")
    amplitude = errors["original_maximum_absolute_pressure"]
    # Normalizing by the mean itself is unstable for a signed wave field.
    mean_change = errors["absolute_difference_mean_pressure"]
    variance_change = errors["absolute_difference_pressure_variance"]
    counts = np.histogram(rebuilt, bins=edges)[0]
    if counts.sum() != field.size or original_counts.sum() != field.size:
        raise ValueError(f"Histogramme incomplet dans {path}")
    tv = np.abs(counts - original_counts).sum() / (2 * field.size)
    return dict(bits=bits, raw_bytes=field.nbytes, quantized_bytes=path.stat().st_size,
                normalized_mean_change=mean_change / amplitude if amplitude else 0.0,
                normalized_variance_change=variance_change / amplitude**2 if amplitude else 0.0,
                histogram_tv=float(tv), **errors)


def analyze_case(directory, case, size, params):
    nodes = (size * params["order"] + 1)**3
    steps = range(0, sample_count(params), params["snap-time-interval"])
    dt = c_float(params["dt"]).value
    fields = directory / "snapshots"
    # Same Rice rule as the TP2 plot. Fix the edges from the raw sequence,
    # then use them for all time steps and both precisions on this mesh.
    minimum, maximum = np.inf, -np.inf
    for step in steps:
        field = load_snapshot(fields / f"snapshot_{step}.bin", nodes)
        minimum = min(minimum, float(field.min()))
        maximum = max(maximum, float(field.max()))
        del field
    edges = shared_edges(minimum, maximum, nodes * len(steps), "rice")
    rows = []
    for step in steps:
        field = load_snapshot(fields / f"snapshot_{step}.bin", nodes)
        counts = np.histogram(field, bins=edges)[0]
        for bits in BITS:
            temporary = directory / f"step_{step}_{bits}.qbin"
            result = evaluate(field, bits, temporary, edges, counts)
            rows.append(dict(case=case, size=size, timestep_index=step, time_seconds=(step + 1) * dt,
                             node_count=nodes, bins=len(edges) - 1, left_edge=edges[0],
                             right_edge=edges[-1], **result))
            temporary.unlink()
        del field
    return rows


def summary_rows(rows):
    # These quantiles describe variation over time, not run-to-run uncertainty.
    for case in CASES:
        for bits in BITS:
            group = [r for r in rows if r["case"] == case and r["bits"] == bits]
            if not group:
                continue
            for key in METRICS:
                stats = summarize(r[key] for r in group)
                count = stats.pop("repetitions")
                worst = max(group, key=lambda row: row[key])
                yield dict(case=case, size=group[0]["size"], bits=bits, metric=key,
                           snapshots=count, worst_step=worst["timestep_index"],
                           worst_time_s=worst["time_seconds"], **stats)


def plot_results(rows, figures):
    # Independent linear axes keep exact zeros and the smaller 16-bit errors visible.
    panels = {
        "field_errors": [("normalized_rmse", "RMSE / max |p|"),
                         ("normalized_maximum_absolute_error", "Erreur maximale / max |p|")],
        "statistics": [("normalized_mean_change", "Écart absolu de moyenne / max |p|"),
                       ("normalized_variance_change", "Écart absolu de variance / (max |p|)²")],
        "histograms": [("histogram_tv", "Distance de variation totale des histogrammes")],
    }
    for name, metrics in panels.items():
        fig, axes = plt.subplots(len(metrics), 2, squeeze=False, figsize=(11, 3.6 * len(metrics)),
                                 layout="constrained", sharex=True)
        for i, (metric, label) in enumerate(metrics):
            for j, bits in enumerate(BITS):
                ax = axes[i, j]
                for case, color, style in zip(CASES, ("#2166ac", "#c45914", "#087859"), ("-", "--", "-.")):
                    group = [r for r in rows if r["case"] == case and r["bits"] == bits]
                    ax.plot([r["time_seconds"] for r in group], [100 * r[metric] for r in group],
                            color=color, linestyle=style, label=f"{case} · N = {group[0]['size']}",
                            marker="." if len(group) < 10 else None)
                ax.set(title=f"{label} · {bits} bits", ylabel="Écart (%)", ylim=(0, None))
                ax.grid(alpha=.22)
                if i == 0:
                    ax.legend(frameon=False, fontsize=9)
                if i == len(metrics) - 1:
                    ax.set_xlabel("Temps simulé (s)")
        fig.savefig(figures / f"quantization_{name}.svg")
        plt.close(fig)


def run(config):
    params = config["parameters"]
    count = len(range(0, sample_count(params), params["snap-time-interval"]))
    nodes = (params["order"] * config["sizes"]["L"] + 1)**3
    peak = snapshot_storage_bytes(nodes, count) + 10 + 2 * nodes
    info = environment(config, config["storage"]["directory"])
    info.update(timing="Qualité uniquement. Une référence brute par taille, sans répétition chronométrée.",
                encoding="rle_explore.quantize sur les mêmes pressions float32, décodage par snapshot_io.",
                quartiles="Dispersion temporelle entre snapshots, quartiles inclusifs.",
                histogram="Classes de Rice communes par taille. TV = somme des écarts absolus des effectifs / (2 × nœuds).",
                normalization="Par snapshot, amplitude brute max |p|, au carré pour la variance. Champ nul exact = 0.")
    output, work = start_campaign("tp3-quantization", config, peak, info)
    rows = []
    for case, size in get_sizes(config, CASES):
        print(f"{case} N={size} · {count} snapshots · 8 et 16 bits", flush=True)
        directory = work / f"{case}-n{size}-raw"
        files, _, _ = simulate(config, directory, size, "raw", output / "receivers.txt")
        rows.extend(analyze_case(directory, case, size, params))
        write_csv(output / "per_field.csv", rows)
        write_csv(output / "summary.csv", list(summary_rows(rows)))
        archive(directory, output, files)
    plot_results(rows, output / "figures")
    work.rmdir()
    print(f"{len(rows)} comparaisons sauvegardées dans {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(load_config(args.config))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, struct.error) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
