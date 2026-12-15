#!/usr/bin/env python3
"""Measure fixed-problem strong scaling of the ad-hoc and in-situ workflows."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from common import (check_storage, cpu_resources, environment, finish_campaign, finish_trial,
                    load_config, run_command, start_campaign, summarize, write_csv)
from compare import MARKERS, MODE_COLORS, STYLES, command, read_run
from estimate_storage import raw_run_bytes


KINDS = ("snapshots", "sismograms")
MODES = ("ad-hoc", "in-situ")
TIMERS = {"compute_seconds": "Calcul de la simulation", "workflow_seconds": "Workflow complet"}
LIBRARY_THREADS = dict.fromkeys((
    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
), "1")


def process_environment(threads):
    settings = os.environ.copy()
    settings.update(LIBRARY_THREADS)
    settings.update(OMP_NUM_THREADS=str(threads), KOKKOS_NUM_THREADS=str(threads),
                    OMP_THREAD_LIMIT=str(threads), OMP_DYNAMIC="FALSE",
                    OMP_PROC_BIND="spread", OMP_PLACES="cores")
    return settings


def check_runtime(text, threads):
    backend = re.findall(r"^Kokkos execution space: (\S+)\s*$", text, re.MULTILINE)
    actual = re.findall(r"^Kokkos host threads: (\d+)\s*$", text, re.MULTILINE)
    if backend != ["OpenMP"]:
        raise ValueError("Cette expérience exige Kokkos/OpenMP ; recompiler si le backend est absent")
    if actual != [str(threads)]:
        raise ValueError(f"Pool Kokkos différent des {threads} threads demandés ; recompiler ou vérifier les ressources")


def execute(config, kind, mode, threads, directory, receivers, analyzer):
    size = config["size"]
    interval = config["parameters"]["snap-time-interval"]
    required = raw_run_bytes(config, size, kind, interval, extra_step=True) if mode == "ad-hoc" else 0
    check_storage(config, required)
    directory.mkdir()
    args = command(config, size, kind, mode, interval, receivers)
    args.append(f"--kokkos-num-threads={threads}")
    simulation_env = process_environment(threads)
    analysis_env = process_environment(1)
    # The same wall clock covers every child process of the workflow.
    start = perf_counter()
    run_command(args, directory, "simulation", simulation_env)
    if mode == "ad-hoc":
        args = [sys.executable, str(analyzer)]
        args.extend(["--snapshots", "snapshots", "--dt", str(config["parameters"]["dt"])]
                    if kind == "snapshots" else ["--sismos", "sismos.bin"])
        run_command(args, directory, "analysis", analysis_env)
    elapsed = perf_counter() - start
    # Reporting and metadata checks are outside the measured workflow.
    check_runtime((directory / "simulation.log").read_text(encoding="utf-8"), threads)
    values, stats, samples = read_run(directory, kind, mode, elapsed, size, config, interval)
    for metric in TIMERS:
        if values[metric] <= 0:
            raise ValueError(f"Durée nulle pour {metric} dans {directory}")
    return values, stats, samples


def scaling_summary(records, *, weak=False):
    """Compare median times against the matching one-thread run for each timer."""
    groups = {}
    for row in records:
        key = row["data"], row["mode"], row["threads"]
        groups.setdefault(key, []).append(row)
    summary = []
    baseline = {}
    for (kind, mode, p), trials in sorted(groups.items()):
        for metric in trials[0]:
            if not metric.endswith(("_seconds", "_mb")):
                continue
            stats = summarize(row[metric] for row in trials)
            item = {"data": kind, "mode": mode, "threads": p, "metric": metric,
                    "unit": "MB" if metric.endswith("_mb") else "s", **stats}
            if metric in TIMERS:
                key = kind, mode, metric
                if p == 1:
                    baseline[key] = stats["median"]
                ratio = baseline[key] / stats["median"]
                # Weak scaling keeps the work per thread fixed.
                item["efficiency"] = 100 * ratio / (1 if weak else p)
                if not weak:
                    item["speedup"] = ratio
            summary.append(item)
    return summary


def plot_scaling(summary, output, config, plt, threads, workload, *, weak=False):
    """Use one row per timer and the same scaling axes for both rows."""
    scaling = "weak" if weak else "strong"
    columns = [("median", "Temps médian (s)"), ("efficiency", "Efficacité (%)")]
    if not weak:
        columns.insert(1, ("speedup", "Accélération T(1) / T(p)"))

    for kind, title in (("snapshots", "Snapshots"), ("sismograms", "Sismogrammes")):
        fig, axes = plt.subplots(2, len(columns), figsize=(4.5 * len(columns), 6.6),
                                 sharex=True, layout="constrained")
        for col, (metric, label) in enumerate(columns):
            axes[0, col].set_title(label)
            if metric != "median":
                axes[1, col].sharey(axes[0, col])

        for row, (timer, label) in enumerate(TIMERS.items()):
            axes[row, 0].set_ylabel(label, weight="bold")
            for mode in MODES:
                values = {r["threads"]: r for r in summary if r["data"] == kind
                          and r["mode"] == mode and r["metric"] == timer}
                for ax, (metric, _) in zip(axes[row], columns):
                    ax.plot(threads, [values[p][metric] for p in threads], label=mode,
                            color=MODE_COLORS[mode], linestyle=STYLES[mode],
                            marker=MARKERS[mode], linewidth=2)
            if not weak:
                axes[row, 1].plot(threads, threads, ":", color="0.4", zorder=1)
            axes[row, -1].axhline(100, linestyle=":", color="0.4", label="Idéal", zorder=1)

        for ax in axes.flat:
            ax.set_xticks(threads)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("Threads CPU")
        handles, labels = axes[0, -1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=3)
        fig.get_layout_engine().set(rect=(0, .07, 1, .93))
        cadence = f"k = {config['parameters']['snap-time-interval']}" if kind == "snapshots" else "chaque pas"
        fig.suptitle(f"{title} · {scaling} scaling OpenMP · {workload} · {cadence}", weight="bold")
        fig.savefig(output / f"{scaling}_scaling_{kind}.svg")
        plt.close(fig)


def plot_results(summary, output, config, plt):
    plot_scaling(summary, output, config, plt, config["threads"], f"N = {config['size']} fixe")


def run_campaign(config, info, plt):
    interval = config["parameters"]["snap-time-interval"]
    peak = max(raw_run_bytes(config, config["size"], kind, interval, extra_step=True) for kind in KINDS)
    output, work = start_campaign("strong-scaling", config, peak, info)
    analyzer = Path(__file__).resolve().parents[1] / "analyze.py"
    records = []
    signatures = {}
    repetitions = config["repetitions"]
    count = len(config["threads"]) * repetitions * len(KINDS) * len(MODES)
    print(f"N={config['size']} fixe ; threads={config['threads']} ; {count} simulations.", flush=True)
    volume = raw_run_bytes(config, config["size"], "snapshots", interval) * repetitions * len(config["threads"])
    print(f"Snapshots et maillages bruts écrits puis supprimés : environ {volume / 1e9:.2f} GB.", flush=True)
    # Reverse the thread sweep on alternate repetitions to limit order bias.
    for kind in KINDS:
        for repeat in range(1, repetitions + 1):
            threads = config["threads"] if repeat % 2 else list(reversed(config["threads"]))
            for p in threads:
                modes = MODES if repeat % 2 else tuple(reversed(MODES))
                for mode in modes:
                    directory = work / f"{kind}-p{p}-run{repeat:02d}-{mode}"
                    print(f"{kind} ; {p} threads ; essai {repeat}/{repetitions} ; {mode}", flush=True)
                    values, stats, actual_samples = execute(config, kind, mode, p, directory,
                                                           output / "receivers.txt", analyzer)
                    keys = ("timestep_index", "node_count") if kind == "snapshots" else ("receiver_index", "sample_count")
                    rows = stats[kind]["per_snapshot" if kind == "snapshots" else "per_receiver"]
                    signature = actual_samples, tuple(tuple(row[key] for key in keys) for row in rows)
                    if signatures.setdefault(kind, signature) != signature:
                        raise ValueError("Les essais n'analysent pas les mêmes pas, nœuds ou récepteurs")
                    records.append({"data": kind, "elements": config["size"], "threads": p,
                                    "mode": mode, "repeat": repeat, "samples": actual_samples, **values})
                    write_csv(output / "runs.csv", records)
                    finish_trial(directory, output)
    summary = scaling_summary(records)
    write_csv(output / "summary.csv", summary)
    figures = output / "figures"
    plot_results(summary, figures, config, plt)
    finish_campaign(output, work, count)
    print(f"Campagne terminée : {output}\nFigures : {figures}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path, "strong")
        resources = cpu_resources()
        limit = resources["physical_cores"] or len(resources["affinity_cpus"])
        if max(config["threads"]) > limit:
            raise ValueError(f"threads dépasse les {limit} cœurs disponibles détectés ; adapter la configuration")
        if resources["physical_cores"] is None:
            print("Topologie physique inconnue : vérifier les cœurs disponibles avant d'interpréter les résultats.")
        info = environment(config, Path(config["storage"]["directory"]))
        if info["build"].get("CMAKE_BUILD_TYPE") != "Release":
            raise ValueError("Compilation Release non confirmée dans CMakeCache.txt ; configurer votre build en Release")
        # Probe initialization only; no physics or timed workflow is run here.
        for p in config["threads"]:
            probe = subprocess.run([config["executable"], f"--kokkos-num-threads={p}", "--help"],
                                   env=process_environment(p), capture_output=True, text=True, check=True)
            check_runtime(probe.stdout, p)
            if "--outputs" not in probe.stdout:
                raise ValueError("Recompiler semproxy : --outputs est absent")
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        def recorded_settings(p):
            return {key: value for key, value in process_environment(p).items()
                    if key.startswith(("OMP_", "KOKKOS_")) or key in LIBRARY_THREADS}
        info.update(resources)
        info.update(executable=config["executable"], python=sys.version, numpy=np.__version__,
                    matplotlib=matplotlib.__version__, OMP_NUM_THREADS=config["threads"],
                    simulation_environment={str(p): recorded_settings(p) for p in config["threads"]},
                    analysis_environment=recorded_settings(1))
        run_campaign(config, info, plt)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
