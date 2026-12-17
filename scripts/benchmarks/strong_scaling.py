#!/usr/bin/env python3
"""Measure fixed-problem strong scaling of the ad-hoc and in-situ workflows."""

import argparse
import csv
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

from common import (checkpoint_csv, check_storage, cpu_resources, environment, finish_campaign, finish_trial,
                    load_config, run_command, start_campaign, summarize)
from compare import MARKERS, MODE_COLORS, STYLES, command, read_run
from estimate_storage import count_receivers, raw_run_bytes, sample_count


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


def trial_plan(config, cases):
    # Reverse both sweeps on alternate repetitions to limit order bias.
    samples = sample_count(config["parameters"])
    for kind in KINDS:
        for repeat in range(1, config["repetitions"] + 1):
            for case in cases if repeat % 2 else reversed(cases):
                for mode in MODES if repeat % 2 else reversed(MODES):
                    yield {"data": kind, **case, "mode": mode, "repeat": repeat, "samples": samples}


def scaling_cases(config):
    return [{"elements": config["size"], "threads": p} for p in config["threads"]]


MEASUREMENTS = ("workflow_seconds", "simulation_seconds", "compute_seconds", "write_raw_seconds",
                "raw_mb", "read_seconds", "analysis_seconds", "write_statistics_seconds",
                "statistics_mb", "write_seconds", "total_mb")


def saved_trials(path, plan):
    """Only reuse a validated prefix of the exact experimental schedule."""
    records = []
    if path.is_symlink():
        raise ValueError(f"Lien symbolique refusé : {path}")
    if not path.exists():
        return records
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != [*plan[0], *MEASUREMENTS]:
            raise ValueError(f"Colonnes de mesure incompatibles dans {path}")
        for i, row in enumerate(reader):
            if i >= len(plan) or any(row[k] != str(v) for k, v in plan[i].items()):
                raise ValueError(f"Essai inattendu ou dupliqué, ligne {i + 2} de {path}")
            if any(not row[k] for k in MEASUREMENTS):
                raise ValueError(f"Mesure incomplète, ligne {i + 2} de {path}")
            values = {k: float(row[k]) for k in MEASUREMENTS}
            if (None in row or not all(math.isfinite(v) and v >= 0 for v in values.values())
                    or any(values[k] <= 0 for k in TIMERS)):
                raise ValueError(f"Mesure invalide, ligne {i + 2} de {path}")
            records.append({**plan[i], **values})
    # Never pair an old run with a fresh one after an interruption.
    return records[:len(records) // len(MODES) * len(MODES)]


def restore_scaling(output, figures, weak):
    """Rebuild missing plots from complete measurements without a compiler or GPU."""
    if any(p.is_symlink() for p in (output, figures, output / "config.json",
                                    output / "environment.json", output / "summary.csv")):
        raise ValueError("Lien symbolique refusé pour la reprise du scaling")
    if not (output / "runs.csv").exists():
        return False
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    json.loads((output / "environment.json").read_text(encoding="utf-8"))
    if weak:
        from weak_scaling import scaling_cases as cases, plot_results as render
    else:
        cases, render = scaling_cases, plot_results
    plan = list(trial_plan(config, cases(config)))
    records = saved_trials(output / "runs.csv", plan)
    if len(records) != len(plan):
        return False
    prefix = "weak" if weak else "strong"
    paths = [figures / f"{prefix}_scaling_{kind}.svg" for kind in KINDS]
    if any(p.is_symlink() for p in paths):
        raise ValueError("Lien symbolique refusé dans le dossier des figures")
    missing = [p for p in paths if not p.is_file() or not p.stat().st_size]
    report = output / "summary.csv"
    summary = scaling_summary(records, weak=weak)
    if not report.is_file() or not report.stat().st_size:
        checkpoint_csv(report, summary)
    if not missing:
        return True
    import matplotlib.pyplot as plt
    figures.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=figures) as tmp:
        render(summary, Path(tmp), config, plt)
        for path in missing:
            (Path(tmp) / path.name).replace(path)
    print(f"Figures régénérées depuis {len(records)} mesures dans {figures}")
    return True


def progress(records, plan):
    done = len(records)
    if not done:
        return
    times = {}
    for row in records:
        times.setdefault(row["threads"], []).append(row["workflow_seconds"])
    average = sum(r["workflow_seconds"] for r in records) / done
    estimates = {p: sum(group) / len(group) for p, group in times.items()}
    remaining = sum(estimates.get(row["threads"], average) for row in plan[done:])
    print(f"{done}/{len(plan)} essais enregistrés · temps de calcul restant estimé "
          f"pour ce benchmark : {timedelta(seconds=round(remaining))}", flush=True)


def scaling_digest(config):
    """Include local changes to the benchmark and compiled solver, even at the same HEAD."""
    scripts = Path(__file__).resolve().parent
    program = Path(config["executable"])
    inputs = [program, *sorted(program.parents[1].glob("src/**/libproxy*.so"))]
    inputs.extend(scripts / name for name in ("common.py", "strong_scaling.py", "weak_scaling.py",
                                              "compare.py", "estimate_storage.py",
                                              "../analyze.py", "../snapshot_io.py"))
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run_trials(config, info, cases, configurations, resume):
    weak = "cases" in config
    name = "weak-scaling" if weak else "strong-scaling"
    plan = list(trial_plan(config, cases))
    interval = config["parameters"]["snap-time-interval"]
    peak = max(raw_run_bytes(config, c["size"], kind, interval, extra_step=True)
               for c in configurations.values() for kind in KINDS)
    info["scaling_sha256"] = scaling_digest(config)
    output, work = start_campaign(name, config, peak, info, resume=resume)
    analyzer = Path(__file__).resolve().parents[1] / "analyze.py"
    receivers = output / "receivers.txt"
    receiver_count = count_receivers(receivers)
    records = saved_trials(output / "runs.csv", plan) if resume else []
    pending = plan[len(records):]
    volume = sum(raw_run_bytes(config, configurations[r["threads"]]["size"], "snapshots", interval)
                 for r in pending if r["data"] == "snapshots" and r["mode"] == "ad-hoc")
    print(f"{name} : {len(records)} essais conservés, {len(pending)} à exécuter. "
          f"Snapshots et maillages restants : environ {volume / 1e9:.2f} GB cumulés.", flush=True)
    progress(records, plan)
    for trial in pending:
        kind, mode, p, repeat = (trial[k] for k in ("data", "mode", "threads", "repeat"))
        current = configurations[p]
        directory = work / f"{kind}-p{p}-run{repeat:02d}-{mode}"
        print(f"{kind} ; {p} threads ; maillage={current['size']} ; "
              f"essai {repeat}/{config['repetitions']} ; {mode}", flush=True)
        values, stats, samples = execute(current, kind, mode, p, directory, receivers, analyzer)
        # read_run already checks every snapshot index, node count and receiver index.
        if samples != trial["samples"] or (kind == "sismograms" and
                                          len(stats[kind]["per_receiver"]) != receiver_count):
            raise ValueError("Nombre de pas ou de récepteurs incorrect")
        target = output / directory.name
        if resume and target.exists():
            if target.is_symlink() or not target.is_dir():
                raise ValueError(f"Rapport de mesure invalide : {target}")
            archive = Path(tempfile.mkdtemp(prefix=".incomplete.", dir=output))
            target.rename(archive / target.name)
        finish_trial(directory, output)
        records.append({**trial, **values})
        checkpoint_csv(output / "runs.csv", records)
        progress(records, plan)
    return output, work, records


def run_campaign(config, info, plt, resume=False):
    configurations = {p: config for p in config["threads"]}
    output, work, records = run_trials(config, info, scaling_cases(config), configurations, resume)
    summary = scaling_summary(records)
    checkpoint_csv(output / "summary.csv", summary)
    figures = output / "figures"
    plot_results(summary, figures, config, plt)
    finish_campaign(output, work, len(records))
    print(f"Campagne terminée : {output}\nFigures : {figures}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reprendre la campagne de run_all.sh")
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
        run_campaign(config, info, plt, args.resume)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
