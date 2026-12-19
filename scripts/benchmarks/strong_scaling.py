#!/usr/bin/env python3
"""Measure fixed-problem strong scaling of the OpenMP simulation."""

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

from common import (checkpoint_csv, check_storage, cpu_core, cpu_resources, environment, finish_campaign, finish_trial,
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


def process_environment(threads, config=None):
    settings = os.environ.copy()
    settings.update(LIBRARY_THREADS)
    settings.update(OMP_NUM_THREADS=str(threads), KOKKOS_NUM_THREADS=str(threads),
                    OMP_THREAD_LIMIT=str(threads), OMP_DYNAMIC="FALSE",
                    OMP_PROC_BIND="spread", OMP_PLACES="cores")
    if config and config.get("protocol") in ("compute", "workflow"):
        settings.update(OMP_PROC_BIND="close", OMP_DISPLAY_AFFINITY="TRUE",
                        OMP_AFFINITY_FORMAT="OpenMP CPU %A")
        if config["cpu_ids"]:
            settings["OMP_PLACES"] = ",".join(f"{{{cpu}}}" for cpu in config["cpu_ids"][:threads])
    return settings


def check_runtime(text, threads):
    backend = re.findall(r"^Kokkos execution space: (\S+)\s*$", text, re.MULTILINE)
    actual = re.findall(r"^Kokkos host threads: (\d+)\s*$", text, re.MULTILINE)
    if backend != ["OpenMP"]:
        raise ValueError("Cette expérience exige Kokkos/OpenMP ; recompiler si le backend est absent")
    if actual != [str(threads)]:
        raise ValueError(f"Pool Kokkos différent des {threads} threads demandés ; recompiler ou vérifier les ressources")


def check_affinity(log, selected, threads, directory):
    affinity = sorted(set(re.findall(r"^OpenMP CPU (.+)$", log, re.MULTILINE)))
    if selected and threads == 1 and not affinity:
        affinity = [str(selected[0])]
    if selected and set(affinity) != set(map(str, selected)):
        raise ValueError(f"Placement OpenMP différent des CPU demandés dans {directory}")
    (directory / "openmp_affinity.json").write_text(json.dumps(affinity) + "\n", encoding="utf-8")


def execute(config, kind, mode, threads, directory, receivers, analyzer):
    size = config["size"]
    interval = config["parameters"]["snap-time-interval"]
    required = raw_run_bytes(config, size, kind, interval, extra_step=True) if mode == "ad-hoc" else 0
    check_storage(config, required)
    directory.mkdir()
    args = command(config, size, kind, mode, interval, receivers)
    args.append(f"--kokkos-num-threads={threads}")
    persistent = config.get("protocol") == "workflow"
    selected = config.get("cpu_ids", [])[:threads]
    if persistent:
        args.append("--fsync-outputs")
    if selected:
        args = ["taskset", "--cpu-list", ",".join(map(str, selected)), *args]
    simulation_env = process_environment(threads, config)
    analysis_env = process_environment(1, config if persistent else None)
    # The same wall clock covers every child process of the workflow.
    start = perf_counter()
    run_command(args, directory, "simulation", simulation_env)
    if mode == "ad-hoc":
        args = [sys.executable, str(analyzer)]
        args.extend(["--snapshots", "snapshots", "--dt", str(config["parameters"]["dt"])]
                    if kind == "snapshots" else ["--sismos", "sismos.bin"])
        if persistent:
            args.append("--fsync-outputs")
        if selected:
            args = ["taskset", "--cpu-list", str(selected[0]), *args]
        run_command(args, directory, "analysis", analysis_env)
    elapsed = perf_counter() - start
    # Reporting and metadata checks are outside the measured workflow.
    log = (directory / "simulation.log").read_text(encoding="utf-8")
    check_runtime(log, threads)
    if persistent:
        check_affinity(log, selected, threads, directory)
    values, stats, samples = read_run(directory, kind, mode, elapsed, size, config, interval, fsync=persistent)
    for metric in TIMERS:
        if values[metric] <= 0:
            raise ValueError(f"Durée nulle pour {metric} dans {directory}")
    return values, stats, samples


def execute_compute(config, trial, directory):
    """Run the same solver with field output, receivers and statistics disabled."""
    size = config["size"]
    ex, ey, ez = (size,) * 3 if isinstance(size, int) else size
    threads = trial["threads"]
    args = [config["executable"], "--outputs", "snapshots", "--mode", "ad-hoc",
            "--ex", str(ex), "--ey", str(ey), "--ez", str(ez),
            "--mesh", "cartesian", "--method", "sem", "--implem", "makutu",
            f"--kokkos-num-threads={threads}"]
    for key, value in config["parameters"].items():
        args.extend([f"--{key}", str(value)])
    selected = config["cpu_ids"][:threads]
    if selected:
        # Pin the process as well as the OpenMP pool. GNU OpenMP does not
        # necessarily report affinity when running with one worker.
        args = ["taskset", "--cpu-list", ",".join(map(str, selected)), *args]
    directory.mkdir()
    start = perf_counter()
    run_command(args, directory, "simulation", process_environment(threads, config))
    elapsed = perf_counter() - start

    log = (directory / "simulation.log").read_text(encoding="utf-8")
    check_runtime(log, threads)
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    order = config["parameters"]["order"]
    if (sim["sample_count"] != trial["samples"] or sim["element_count"] != ex * ey * ez
            or sim["node_count"] != math.prod(order * n + 1 for n in (ex, ey, ez))):
        raise ValueError(f"Nombre de pas ou maillage incorrect dans {directory}")
    if (sim["outputs"] != "snapshots" or report["in_situ"] is not None
            or any(sim[key] != 0 for key in ("snapshot_count", "receiver_count",
                                             "snapshot_mb", "mesh_mb", "sismogram_mb"))
            or any((directory / name).exists() for name in ("snapshots", "sismos.bin"))):
        raise ValueError(f"Sorties de données inattendues dans {directory}")
    compute = sim["compute_seconds"]
    if not math.isfinite(compute) or compute <= 0:
        raise ValueError(f"Temps de calcul invalide dans {directory}")
    check_affinity(log, selected, threads, directory)
    return {"workflow_seconds": elapsed, "compute_seconds": compute,
            "compute_per_step_seconds": compute / trial["samples"]}


def compute_summary(records, weak):
    groups = {}
    for row in records:
        groups.setdefault(row["threads"], []).append(row["compute_per_step_seconds"])
    baseline = summarize(groups[1])["median"]
    scale = 100 if weak else 1
    summary = []
    for p, values in sorted(groups.items()):
        stats = summarize(values)
        summary.append({"threads": p, "unit": "s/pas", **stats,
                        "ratio": scale * baseline / stats["median"],
                        "ratio_min": scale * baseline / stats["max"],
                        "ratio_max": scale * baseline / stats["min"]})
    return summary


def plot_compute(summary, output, config, plt, *, weak):
    threads = [row["threads"] for row in summary]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(threads, [100] * len(threads) if weak else threads, "--",
            color="0.45", label="Idéal")
    ax.fill_between(threads, [r["ratio_min"] for r in summary], [r["ratio_max"] for r in summary],
                    color="#2878b5", alpha=.2, label="Min–max")
    ax.plot(threads, [r["ratio"] for r in summary], "o-", color="#2878b5", label="Médiane")
    ax.set_xticks(threads)
    ax.set_xlabel("Threads CPU")
    ax.set_ylabel("Efficacité faible (%)" if weak else "Accélération T(1) / T(p)")
    if weak:
        elements = math.prod(config["cases"][0][axis] for axis in ("ex", "ey", "ez"))
        ax.set_title(f"Weak scaling OpenMP · {elements:,} éléments/thread".replace(",", " "))
    else:
        ax.set_title(f"Strong scaling OpenMP · {config['size']}³ éléments")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output / ("weak_scaling.svg" if weak else "strong_scaling.svg"))
    plt.close(fig)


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
                # Normalize dispersion by the same median one-thread reference.
                scale = 100 if weak else 1
                item["ratio_min"] = scale * baseline[key] / stats["max"]
                item["ratio_max"] = scale * baseline[key] / stats["min"]
                if not weak:
                    item["speedup"] = ratio
            summary.append(item)
    return summary


def plot_scaling(summary, output, config, plt, threads, workload, *, weak=False):
    """Compare solver time, full workflow time and workflow scaling."""
    scaling = "weak" if weak else "strong"
    panels = [("compute_seconds", "median", "Calcul du solveur", "Temps (s)"),
              ("workflow_seconds", "median", "Workflow complet", "Temps (s)"),
              ("workflow_seconds", "efficiency" if weak else "speedup",
               "Efficacité du workflow" if weak else "Accélération du workflow",
               "Efficacité faible (%)" if weak else "Accélération T(1) / T(p)")]

    for kind, title in (("snapshots", "Snapshots"), ("sismograms", "Sismogrammes")):
        fig, axes = plt.subplots(1, len(panels), figsize=(13.5, 4.6),
                                 sharex=True, layout="constrained")
        for ax, (timer, metric, label, ylabel) in zip(axes, panels):
            ax.set(title=label, ylabel=ylabel)
            for mode in MODES:
                values = {r["threads"]: r for r in summary if r["data"] == kind
                          and r["mode"] == mode and r["metric"] == timer}
                lower, upper = ("min", "max") if metric == "median" else ("ratio_min", "ratio_max")
                ax.fill_between(threads, [values[p][lower] for p in threads],
                                [values[p][upper] for p in threads], color=MODE_COLORS[mode], alpha=.15)
                ax.plot(threads, [values[p][metric] for p in threads], label=mode,
                        color=MODE_COLORS[mode], linestyle=STYLES[mode],
                        marker=MARKERS[mode], linewidth=2)
            if metric != "median":
                ax.plot(threads, [100] * len(threads) if weak else threads, ":",
                        color="0.4", label="Idéal", zorder=1)
            ax.set_xticks(threads)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Threads CPU")
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=3)
        fig.get_layout_engine().set(rect=(0, .09, 1, .93))
        cadence = f"k = {config['parameters']['snap-time-interval']}" if kind == "snapshots" else "chaque pas"
        fig.suptitle(f"{title} · {scaling} scaling OpenMP · {workload} · {cadence}\nMédiane et min–max",
                     weight="bold")
        fig.savefig(output / f"{scaling}_scaling_{kind}.svg")
        plt.close(fig)


def plot_results(summary, output, config, plt):
    plot_scaling(summary, output, config, plt, config["threads"], f"{config['size']}³ éléments")


def trial_plan(config, cases):
    # Reverse the thread sweep on alternate repetitions to limit order bias.
    samples = sample_count(config["parameters"])
    if config.get("protocol") == "compute":
        for repeat in range(1, config["repetitions"] + 1):
            for case in cases if repeat % 2 else reversed(cases):
                yield {**case, "repeat": repeat, "samples": samples}
        return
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
COMPUTE_MEASUREMENTS = ("workflow_seconds", "compute_seconds", "compute_per_step_seconds")
PERSISTENT_MEASUREMENTS = MEASUREMENTS + ("raw_fsync_seconds", "statistics_fsync_seconds",
                                         "raw_persistence_seconds", "statistics_persistence_seconds",
                                         "write_persistence_seconds")


def saved_trials(path, plan, protocol=None):
    """Only reuse a validated prefix of the exact experimental schedule."""
    records = []
    if path.is_symlink():
        raise ValueError(f"Lien symbolique refusé : {path}")
    if not path.exists():
        return records
    compute = "mode" not in plan[0]
    columns = COMPUTE_MEASUREMENTS if compute else MEASUREMENTS
    if protocol == "workflow":
        columns = PERSISTENT_MEASUREMENTS
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != [*plan[0], *columns]:
            raise ValueError(f"Colonnes de mesure incompatibles dans {path}")
        for i, row in enumerate(reader):
            if i >= len(plan) or any(row[k] != str(v) for k, v in plan[i].items()):
                raise ValueError(f"Essai inattendu ou dupliqué, ligne {i + 2} de {path}")
            if any(not row[k] for k in columns):
                raise ValueError(f"Mesure incomplète, ligne {i + 2} de {path}")
            values = {k: float(row[k]) for k in columns}
            if (None in row or not all(math.isfinite(v) and v >= 0 for v in values.values())
                    or any(values[k] <= 0 for k in TIMERS)):
                raise ValueError(f"Mesure invalide, ligne {i + 2} de {path}")
            if compute and not math.isclose(values["compute_per_step_seconds"],
                                            values["compute_seconds"] / plan[i]["samples"]):
                raise ValueError(f"Temps par pas incohérent, ligne {i + 2} de {path}")
            records.append({**plan[i], **values})
    # Never pair an old run with a fresh one after an interruption.
    return records if compute else records[:len(records) // len(MODES) * len(MODES)]


def write_scaling_outputs(config, records, output, figures, *, weak):
    compute = config.get("protocol") == "compute"
    prefix = "weak" if weak else "strong"
    names = [f"{prefix}_scaling.svg"] if compute else [f"{prefix}_scaling_{kind}.svg" for kind in KINDS]
    paths = [figures / name for name in names]
    report = output / "summary.csv"
    if any(p.is_symlink() for p in [report, *paths]):
        raise ValueError("Lien symbolique refusé dans les résultats")
    missing = [p for p in paths if not p.is_file() or not p.stat().st_size]
    if not missing and report.is_file() and report.stat().st_size:
        return
    summary = compute_summary(records, weak) if compute else scaling_summary(records, weak=weak)
    if not report.is_file() or not report.stat().st_size:
        checkpoint_csv(report, summary)
    if missing:
        import matplotlib.pyplot as plt
        figures.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=figures) as tmp:
            if compute:
                plot_compute(summary, Path(tmp), config, plt, weak=weak)
            elif weak:
                from weak_scaling import plot_results as render
                render(summary, Path(tmp), config, plt)
            else:
                plot_results(summary, Path(tmp), config, plt)
            for path in missing:
                (Path(tmp) / path.name).replace(path)
        print(f"Figures disponibles dans {figures}", flush=True)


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
        from weak_scaling import scaling_cases as cases
    else:
        cases = scaling_cases
    plan = list(trial_plan(config, cases(config)))
    records = saved_trials(output / "runs.csv", plan, config.get("protocol"))
    if len(records) != len(plan):
        return False
    write_scaling_outputs(config, records, output, figures, weak=weak)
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
    compute = config.get("protocol") == "compute"
    name = "weak-scaling" if weak else "strong-scaling"
    plan = list(trial_plan(config, cases))
    interval = config["parameters"]["snap-time-interval"]
    peak = 0 if compute else max(raw_run_bytes(config, c["size"], kind, interval, extra_step=True)
                                 for c in configurations.values() for kind in KINDS)
    info["scaling_sha256"] = scaling_digest(config)
    output, work = start_campaign(name, config, peak, info, resume=resume)
    analyzer = Path(__file__).resolve().parents[1] / "analyze.py"
    receivers = output / "receivers.txt"
    receiver_count = None if compute else count_receivers(receivers)
    records = saved_trials(output / "runs.csv", plan, config.get("protocol")) if resume else []
    pending = plan[len(records):]
    print(f"{name} : {len(records)} essais conservés, {len(pending)} à exécuter.", flush=True)
    if not compute:
        volume = sum(raw_run_bytes(config, configurations[r["threads"]]["size"], "snapshots", interval)
                     for r in pending if r["data"] == "snapshots" and r["mode"] == "ad-hoc")
        print(f"Snapshots et maillages restants : environ {volume / 1e9:.2f} GB cumulés.", flush=True)
    progress(records, plan)
    for trial in pending:
        p, repeat = trial["threads"], trial["repeat"]
        current = configurations[p]
        print(f"{p} threads, maillage {current['size']}, essai {repeat}/{config['repetitions']}", flush=True)
        if compute:
            directory = work / f"compute-p{p}-run{repeat:02d}"
            values = execute_compute(current, trial, directory)
        else:
            kind, mode = trial["data"], trial["mode"]
            directory = work / f"{kind}-p{p}-run{repeat:02d}-{mode}"
            print(f"{kind}, {mode}", flush=True)
            values, stats, samples = execute(current, kind, mode, p, directory, receivers, analyzer)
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


def run_scaling(config, cases, configurations, resume):
    threads = list(configurations)
    info = scaling_environment(config, threads)
    if config.get("protocol") == "workflow":
        for current in configurations.values():
            current["cpu_ids"] = config["cpu_ids"]
    output, work, records = run_trials(config, info, cases, configurations, resume)
    figures = output / "figures"
    write_scaling_outputs(config, records, output, figures, weak="cases" in config)
    finish_campaign(output, work, len(records))
    print(f"Campagne terminée : {output}")
    return output


def scaling_environment(config, threads):
    resources = cpu_resources()
    limit = resources["physical_cores"] or len(resources["affinity_cpus"])
    if max(threads) > limit:
        raise ValueError(f"Le scaling demande {max(threads)} threads pour {limit} cœurs disponibles")
    cpus = config.get("cpu_ids", [])
    if config.get("protocol") == "workflow":
        # Select one logical CPU per physical core. On Intel hybrid CPUs, prefer
        # a homogeneous PMU group instead of mixing performance and efficiency cores.
        candidates = resources["affinity_cpus"]
        groups = []
        for pmu in ("cpu_core", "cpu_atom"):
            path = Path("/sys/devices") / pmu / "cpus"
            if not path.is_file():
                continue
            allowed = set()
            for entry in path.read_text().strip().split(","):
                bounds = list(map(int, entry.split("-")))
                allowed.update(range(bounds[0], bounds[-1] + 1))
            groups.append([cpu for cpu in candidates if cpu in allowed])
        if groups and cpus and not any(set(cpus).issubset(group) for group in groups):
            raise ValueError("cpu_ids mélange des cœurs de types différents")
        if not cpus:
            for group in groups or [candidates]:
                available = {}
                for cpu in group:
                    available.setdefault(cpu_core(cpu), cpu)
                if len(available) >= max(threads):
                    cpus = list(available.values())[:max(threads)]
                    break
            if not cpus:
                raise ValueError("Nombre de cœurs physiques de même type insuffisant pour le scaling")
            config["cpu_ids"] = cpus
    if cpus:
        if len(cpus) < max(threads) or not set(cpus).issubset(resources["affinity_cpus"]):
            raise ValueError("cpu_ids doit couvrir tous les threads et respecter l'affinité disponible")
        if len({cpu_core(cpu) for cpu in cpus}) != len(cpus):
            raise ValueError("cpu_ids doit désigner un seul processeur logique par cœur physique")
    if resources["physical_cores"] is None:
        print("Topologie physique inconnue, vérifier les cœurs disponibles avant d'interpréter les résultats.")

    # Keep the Python driver unbound when importing OpenMP-enabled libraries.
    # Each child process receives its own affinity settings.
    os.environ["OMP_PROC_BIND"] = "false"
    import matplotlib
    matplotlib.use("Agg")
    info = environment(config, Path(config["storage"]["directory"]))
    if info["build"].get("CMAKE_BUILD_TYPE") != "Release":
        raise ValueError("Compilation Release non confirmée dans CMakeCache.txt")
    for p in threads:
        probe = subprocess.run([config["executable"], f"--kokkos-num-threads={p}", "--help"],
                               env=process_environment(p, config), capture_output=True, text=True, check=True)
        check_runtime(probe.stdout, p)
        if "--outputs" not in probe.stdout:
            raise ValueError("Recompiler semproxy pour disposer de l'option --outputs")
        if config.get("protocol") == "workflow" and "--fsync-outputs" not in probe.stdout:
            raise ValueError("Recompiler semproxy pour disposer de --fsync-outputs")

    def recorded_settings(p, setup):
        return {key: value for key, value in process_environment(p, setup).items()
                if key.startswith(("OMP_", "KOKKOS_")) or key in LIBRARY_THREADS}

    info.update(resources, executable=config["executable"], OMP_NUM_THREADS=threads,
                simulation_environment={str(p): recorded_settings(p, config) for p in threads},
                analysis_environment=None if config.get("protocol") == "compute" else
                recorded_settings(1, config if config.get("protocol") == "workflow" else None))
    if config.get("protocol") == "workflow":
        info.update(cache_policy="Écritures synchronisées (fsync). Relecture immédiate sans purge du cache.",
                    timing="Temps mural du workflow complet. Post-traitement ad-hoc sur un cœur. Validation hors chronométrage.")
    return info


def main(experiment="strong", prepare=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reprendre la campagne de run_all.sh")
    args = parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path, experiment)
        if prepare is None:
            cases = scaling_cases(config)
            configurations = {p: config for p in config["threads"]}
        else:
            cases, configurations = prepare(config)
        run_scaling(config, cases, configurations, args.resume)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
