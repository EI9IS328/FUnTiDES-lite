#!/usr/bin/env python3
"""TP2 histogram validation and paired in-situ overhead on S/M/L.

Run python3 scripts/benchmarks/benchmark_histogram.py scripts/benchmarks/config.json
One ad-hoc reference fixes Rice bins per mesh, outside all timed pairs.
"""

import argparse
from ctypes import c_float
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (CASES, PROJECT_ROOT, environment, finish_campaign, finish_trial,
                    get_sizes, load_config, run_command, start_campaign, summarize, write_csv)
from compare import command, number, read_run
from estimate_storage import raw_run_bytes, sample_count

sys.path.insert(0, str(PROJECT_ROOT))
from scripts.visualisation.pressure_histogram import (
    analyze_histograms, read_in_situ_histograms, write_edges,
)


def check_run(directory, config, size):
    params = config["parameters"]
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = metrics["simulation"]
    expected = dict(outputs="snapshots", receiver_count=0, order=params["order"],
                    node_count=(size * params["order"] + 1)**3, sample_count=sample_count(params),
                    dt_seconds=c_float(params["dt"]).value, snapshot_interval=params["snap-time-interval"])
    if any(sim[key] != value for key, value in expected.items()):
        raise ValueError(f"Configuration incohérente dans {directory}")
    return metrics


def reference(config, size, directory, output, edges_path):
    k = config["parameters"]["snap-time-interval"]
    directory.mkdir()
    run_command(command(config, size, "snapshots", "ad-hoc", k, None), directory, "simulation")
    metrics = check_run(directory, config, size)
    sim = metrics["simulation"]
    steps = range(0, sim["sample_count"], k)
    if metrics["in_situ"] is not None or sim["snapshot_count"] != len(steps):
        raise ValueError(f"Référence ad-hoc incorrecte dans {directory}")
    report = analyze_histograms(directory / "snapshots", steps, sim["dt_seconds"])
    if report["node_count"] != sim["node_count"]:
        raise ValueError(f"Maillage de référence incorrect dans {directory}")
    write_edges(edges_path, report["binning"]["edges"])
    # The binary fields can be removed once the reference counts are saved.
    report.pop("snapshot_directory")
    (directory / "histograms.json").write_text(
        json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")
    finish_trial(directory, output)
    return report


def differences(reference, measured):
    if (reference["node_count"] != measured["node_count"]
            or reference["binning"]["edges"] != measured["binning"]["edges"]
            or len(reference["snapshots"]) != len(measured["snapshots"])):
        raise ValueError("Maillages, bornes ou nombres d’histogrammes différents")
    for left, right in zip(reference["snapshots"], measured["snapshots"]):
        if any(left[k] != right[k] for k in ("timestep_index", "time_seconds")):
            raise ValueError("Instants différents entre ad-hoc et in-situ")
        # Include both tails in total variation. No acceptance threshold.
        def counts(row):
            return np.array([row["below"], *row["counts"], row["above"]], dtype=np.int64)

        delta = np.abs(counts(right) - counts(left))
        yield dict(step=left["timestep_index"], time_s=left["time_seconds"],
                   different_bins=int(np.count_nonzero(delta)), max_count_difference=int(delta.max()),
                   below=right["below"], above=right["above"],
                   total_variation=float(delta.sum()) / (2 * reference["node_count"]))


def measure(config, size, directory, edges_path, ref):
    k = config["parameters"]["snap-time-interval"]
    args = command(config, size, "snapshots", "in-situ", k, None)
    if edges_path:
        args.extend(["--histogram-edges", str(edges_path)])
    directory.mkdir()
    start = perf_counter()
    run_command(args, directory, "simulation")
    elapsed = perf_counter() - start
    metrics = check_run(directory, config, size)
    values, stats, _ = read_run(directory, "snapshots", "in-situ", elapsed, size, config, k)
    timing = metrics["in_situ"]["snapshots"]
    count = len(ref["snapshots"])
    if (timing.get("histogram_count", 0) != (count if edges_path else 0)
            or ("histogram_edges" in stats["snapshots"]) != bool(edges_path)
            or any(("histogram" in r) != bool(edges_path) for r in stats["snapshots"]["per_snapshot"])):
        raise ValueError(f"Activation de l’histogramme incohérente dans {directory}")
    histogram_s = number(timing.get("histogram_seconds", 0), "histogram_seconds")
    if histogram_s > values["analysis_seconds"] or not values["simulation_seconds"]:
        raise ValueError(f"Chronométrage incorrect dans {directory}")
    values.update(histogram_seconds=histogram_s, histogram_seconds_per_field=histogram_s / count)
    checks = []
    if edges_path:
        measured = read_in_situ_histograms(directory / "statistics_in-situ.json", None)
        checks = list(differences(ref, measured))
    return values, checks


def plot_distributions(references, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained", sharey=True)
    fig.suptitle("Distribution de la pression aux nœuds · référence ad-hoc")
    for ax, (size, ref) in zip(axes, references):
        rows = ref["snapshots"]
        # Match the three TP1 propagation frames, or spread them over a short run.
        indices = [min(range(len(rows)), key=lambda i: abs(rows[i]["time_seconds"] - t))
                   for t in (0.4, 0.6, 0.8)]
        if len(set(indices)) < 3:
            indices = sorted({0, len(rows) // 2, len(rows) - 1})
        edges = np.asarray(ref["binning"]["edges"])
        for i, color in zip(indices, ("#2166ac", "#c45914", "#087859")):
            density = np.array(rows[i]["density"])
            ax.stairs(np.where(density > 0, density, np.nan), edges, baseline=None,
                      label=f"{rows[i]['time_seconds']:.4g} s", color=color, lw=1.5)
        ax.set_xscale("symlog", linthresh=float(np.diff(edges).min()))
        ax.set(yscale="log", xlabel="Pression (unités du modèle)", title=f"N = {size}")
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("Densité de probabilité")
    fig.savefig(path)
    plt.close(fig)


def run(config):
    if "--histogram-edges" not in subprocess.check_output([config["executable"], "--help"], text=True):
        raise ValueError("Recompiler semproxy avec --histogram-edges")
    k = config["parameters"]["snap-time-interval"]
    peak = raw_run_bytes(config, config["sizes"]["L"], "snapshots", k)
    info = environment(config, config["storage"]["directory"])
    info.update(timing="Paires in-situ avec et sans histogramme CPU. Temps total C++ avec initialisation "
                       "et finalisation. histogram_seconds est inclus dans analysis_seconds.",
                histogram="Référence ad-hoc hors chronométrage. Classes de Rice par taille sur tous les "
                          "instants retenus. Variation totale avec les deux classes hors plage.",
                validation="Simulations indépendantes. Les écarts incluent la variabilité numérique du solveur.")
    output, work = start_campaign("tp2-histogram", config, peak, info)
    runs, validation, summary, references = [], [], [], []
    for case, size in get_sizes(config, CASES):
        print(f"{case} N={size} · référence ad-hoc", flush=True)
        edges = output / f"edges_{case}.txt"
        ref = reference(config, size, work / f"{case}-reference", output, edges)
        references.append((size, ref))
        pairs = []
        for repeat in range(1, config["repetitions"] + 1):
            order = ("baseline", "histogram") if repeat % 2 else ("histogram", "baseline")
            pair = {}
            for position, kind in enumerate(order, 1):
                print(f"{case} N={size} · essai {repeat} · {kind}", flush=True)
                directory = work / f"{case}-run{repeat:02d}-{kind}"
                values, checks = measure(config, size, directory, edges if kind == "histogram" else None, ref)
                pair[kind] = values
                key = dict(case=case, size=size, repeat=repeat)
                runs.append(dict(**key, kind=kind, position=position, **values))
                validation.extend({**key, **row} for row in checks)
                write_csv(output / "runs.csv", runs)
                if checks:
                    write_csv(output / "validation.csv", validation)
                finish_trial(directory, output)
            base, hist = pair["baseline"], pair["histogram"]
            extra = hist["simulation_seconds"] - base["simulation_seconds"]
            pairs.append(dict(overhead_seconds=extra, overhead_percent=100 * extra / base["simulation_seconds"],
                              histogram_seconds=hist["histogram_seconds"],
                              histogram_seconds_per_field=hist["histogram_seconds_per_field"],
                              extra_output_bytes=round((hist["statistics_mb"] - base["statistics_mb"]) * 1e6),
                              max_total_variation=max(r["total_variation"] for r in validation
                                                      if r["case"] == case and r["repeat"] == repeat)))
        for metric in pairs[0]:
            summary.append(dict(case=case, size=size, metric=metric,
                                **summarize(p[metric] for p in pairs)))
        write_csv(output / "summary.csv", summary)
    plot_distributions(references, output / "figures/histogram_evolution.svg")
    finish_campaign(output, work, 2 * len(CASES) * config["repetitions"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(load_config(args.config))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
