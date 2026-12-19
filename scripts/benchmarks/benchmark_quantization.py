#!/usr/bin/env python3
"""TP3 quality on identical float32 fields. Run benchmark_quantization.py config.json.

One simulation per S/M/L mesh and bit depth. Compare the files written by
semproxy against their float32 reference from the same time step and run.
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
from common import (CASES, check_storage, environment, get_sizes, load_config, probe,
                    start_campaign, summarize, write_csv)
from estimate_storage import sample_count, snapshot_storage_bytes
from evaluate_quantization import compare_fields
from scripts.snapshot_io import load_snapshot
from scripts.visualisation.pressure_histogram import shared_edges


BITS = (8, 16)
EXTREMA = ("minimum_pressure", "maximum_pressure", "maximum_absolute_pressure")
METRICS = ("normalized_rmse", "normalized_maximum_absolute_error",
           "normalized_mean_change", "normalized_variance_change", "histogram_tv",
           *("absolute_difference_" + key for key in EXTREMA + ("mean_pressure", "pressure_variance")))


def evaluate(field, bits, path, edges, original_counts):
    with path.open("rb") as source:
        stored_bits, encoding, minimum, maximum = struct.unpack("=BBff", source.read(10))
    if (stored_bits != bits or encoding != 0
            or minimum != float(field.min()) or maximum != float(field.max())):
        raise ValueError(f"En-tête incompatible avec les pressions brutes dans {path}")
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


def analyze_case(directory, case, size, bits, params):
    nodes = (size * params["order"] + 1)**3
    steps = range(0, sample_count(params), params["snap-time-interval"])
    dt = c_float(params["dt"]).value
    fields = directory / "snapshots"
    # Same Rice rule as the TP2 plot. Fix the edges from the raw sequence,
    # then use them for all time steps of this run and its reconstructions.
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
        result = evaluate(field, bits, fields / f"snapshot_{step}.qbin", edges, counts)
        rows.append(dict(case=case, size=size, timestep_index=step, time_seconds=(step + 1) * dt,
                         node_count=nodes, bins=len(edges) - 1, left_edge=edges[0],
                         right_edge=edges[-1], **result))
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
        fig.savefig(figures / f"quantization_{name}.pdf")
        plt.close(fig)


def run(config):
    help_text = probe(config["executable"], "--help") or ""
    if "--quantization-reference" not in help_text:
        raise ValueError("Recompiler semproxy pour produire les références de quantification")
    params = config["parameters"]
    count = len(range(0, sample_count(params), params["snap-time-interval"]))
    nodes = (params["order"] * config["sizes"]["L"] + 1)**3
    peak = snapshot_storage_bytes(nodes, count) + count * (10 + 2 * nodes)
    info = environment(config, config["storage"]["directory"])
    info.update(timing="Qualité uniquement. Une simulation par taille et par précision, sans répétition chronométrée.",
                encoding="Pressions brutes et qbin écrits par semproxy au même pas. Décodage par snapshot_io.",
                quartiles="Dispersion temporelle entre snapshots, quartiles inclusifs.",
                histogram="Classes de Rice communes au brut et au reconstruit de chaque essai. "
                          "TV = somme des écarts absolus des effectifs / (2 × nœuds).",
                normalization="Par snapshot, amplitude brute max |p|, au carré pour la variance. Champ nul exact = 0.")
    output, work = start_campaign("tp3-quantization", config, peak, info)
    rows = []
    for case, size in get_sizes(config, CASES):
        nodes = (params["order"] * size + 1)**3
        for bits in BITS:
            print(f"{case} N={size} · {count} paires brut/qbin · {bits} bits", flush=True)
            check_storage(config, snapshot_storage_bytes(nodes, count) + count * (10 + bits // 8 * nodes))
            directory = work / f"{case}-n{size}-q{bits}-validation"
            files, _, _ = simulate(config, directory, size, f"q{bits}", output / "receivers.txt",
                                   raw_reference=True)
            rows.extend(analyze_case(directory, case, size, bits, params))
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
