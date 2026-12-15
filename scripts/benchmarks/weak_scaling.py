#!/usr/bin/env python3
"""Measure OpenMP weak scaling with a constant number of elements per thread."""

import argparse
import math
from pathlib import Path
import subprocess
import sys

from common import (cpu_resources, environment, finish_campaign, finish_trial, load_config,
                    start_campaign, write_csv)
from estimate_storage import raw_run_bytes
from strong_scaling import (
    KINDS, MODES, LIBRARY_THREADS, check_runtime, execute,
    process_environment, scaling_summary,
)


AXES = ("ex", "ey", "ez")
LENGTHS = ("lx", "ly", "lz")


def case_config(config, case):
    """Grow physical lengths with the mesh to preserve each element's dimensions."""
    base = config["cases"][0]
    lengths = {length: config["parameters"][length] * case[axis] / base[axis]
               for length, axis in zip(LENGTHS, AXES)}
    return {**config, "size": tuple(case[axis] for axis in AXES),
            "parameters": {**config["parameters"], **lengths}}


def node_count(config, case):
    return math.prod(config["parameters"]["order"] * case[axis] + 1 for axis in AXES)


def plot_results(summary, output, config, plt):
    threads = [case["threads"] for case in config["cases"]]
    ticks = [f"{case['threads']}\n{case['ex']}×{case['ey']}×{case['ez']}" for case in config["cases"]]
    elements = math.prod(config["cases"][0][axis] for axis in AXES)
    for kind, title in (("snapshots", "Snapshots"), ("sismograms", "Sismogrammes")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for mode, color, style, marker in (("ad-hoc", "#2878b5", "-", "o"),
                                          ("in-situ", "#e58525", "--", "^")):
            rows = sorted((r for r in summary if r["metric"] == "workflow_seconds"
                           and r["data"] == kind and r["mode"] == mode),
                          key=lambda r: r["threads"])
            for ax, metric in zip(axes, ("median", "efficiency")):
                ax.plot([r["threads"] for r in rows], [r[metric] for r in rows],
                        color=color, linestyle=style, marker=marker, label=mode)
        axes[1].axhline(100, linestyle=":", color="gray", label="Idéal : 100 %")
        for ax, label in zip(axes, ("Temps médian du workflow (s)", "Efficacité faible : 100 × T(1)/T(p) (%)")):
            ax.set(xlabel="Threads CPU / maillage (ex×ey×ez)", ylabel=label)
            ax.set_xticks(threads)
            ax.set_xticklabels(ticks)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.25)
            ax.legend(handlelength=3)
        cadence = (f"mêmes instants entre approches, k={config['parameters']['snap-time-interval']}"
                   if kind == "snapshots" else "récepteurs fixes, chaque pas")
        fig.suptitle(f"{title} — weak scaling Kokkos/OpenMP, {elements} éléments/thread\n"
                     f"{config['repetitions']} répétitions, médianes ; {cadence}")
        fig.tight_layout()
        fig.savefig(output / f"weak_scaling_{kind}.svg")
        plt.close(fig)


def run_campaign(config, info, plt):
    sizes = [tuple(c[a] for a in AXES) for c in config["cases"]]
    interval = config["parameters"]["snap-time-interval"]
    peak = max(raw_run_bytes(config, size, kind, interval, extra_step=True)
               for size in sizes for kind in KINDS)
    output, work = start_campaign("weak-scaling", config, peak, info)
    analyzer = Path(__file__).resolve().parents[1] / "analyze.py"
    repetitions = config["repetitions"]
    count = len(config["cases"]) * repetitions * len(KINDS) * len(MODES)
    print(f"Weak scaling : {count} simulations ; récepteurs fixes.", flush=True)
    volume = sum(raw_run_bytes(config, size, "snapshots", interval) for size in sizes) * repetitions
    print(f"Snapshots et maillages bruts écrits puis supprimés : environ {volume / 1e9:.2f} GB.", flush=True)
    records = []
    signatures = {}
    for kind in KINDS:
        for repeat in range(1, repetitions + 1):
            cases = config["cases"] if repeat % 2 else list(reversed(config["cases"]))
            for case in cases:
                current = case_config(config, case)
                p = case["threads"]
                modes = MODES if repeat % 2 else tuple(reversed(MODES))
                for mode in modes:
                    directory = work / f"{kind}-p{p}-run{repeat:02d}-{mode}"
                    print(f"{kind} ; {p} threads ; maillage={current['size']} ; essai {repeat}/{repetitions} ; {mode}", flush=True)
                    values, stats, actual_samples = execute(current, kind, mode, p, directory,
                                                           output / "receivers.txt", analyzer)
                    if values["workflow_seconds"] <= 0:
                        raise ValueError("Temps du workflow nul")
                    rows = stats[kind]["per_snapshot" if kind == "snapshots" else "per_receiver"]
                    # Mesh sizes change; the temporal sampling and receivers must not.
                    signature = actual_samples, tuple(row["timestep_index" if kind == "snapshots" else "receiver_index"] for row in rows)
                    if signatures.setdefault(kind, signature) != signature:
                        raise ValueError("Les essais n'analysent pas les mêmes pas ou récepteurs")
                    elements = math.prod(current["size"])
                    records.append({"data": kind, **case,
                                    **{key: current["parameters"][key] for key in LENGTHS},
                                    "element_count": elements, "elements_per_thread": elements // p,
                                    "node_count": node_count(config, case),
                                    "nodes_per_thread": node_count(config, case) / p,
                                    "mode": mode, "repeat": repeat, "samples": actual_samples, **values})
                    write_csv(output / "runs.csv", records)
                    finish_trial(directory, output)
    summary = scaling_summary(records, weak=True)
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
        config = load_config(config_path, "weak")
        threads = [case["threads"] for case in config["cases"]]
        resources = cpu_resources()
        limit = resources["physical_cores"] or len(resources["affinity_cpus"])
        if max(threads) > limit:
            raise ValueError(f"threads dépasse les {limit} cœurs disponibles détectés ; adapter la configuration")
        if resources["physical_cores"] is None:
            print("Topologie physique inconnue : vérifier les cœurs disponibles avant d'interpréter les résultats.")
        info = environment(config, Path(config["storage"]["directory"]))
        if info["build"].get("CMAKE_BUILD_TYPE") != "Release":
            raise ValueError("Compilation Release non confirmée dans CMakeCache.txt ; configurer votre build en Release")
        for p in threads:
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
                    matplotlib=matplotlib.__version__, OMP_NUM_THREADS=threads,
                    simulation_environment={str(p): recorded_settings(p) for p in threads},
                    analysis_environment=recorded_settings(1))
        run_campaign(config, info, plt)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
