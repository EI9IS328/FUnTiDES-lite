"""TP2 step 5. Run after TP1 with the same build and machine.

python3 scripts/benchmarks/scalability_model.py benchmarks/results/tp1-ad-hoc

TP1 includes receivers. The complementary runs isolate snapshots. Compare growth
within each series, not absolute times across the two workloads. Fit log-log
slopes to one median per size, independently of the theoretical guides anchored
at L. Extrapolation assumes the L processing and output rates
remain constant, without modelling distributed communication or memory limits.
"""

import argparse
import csv
from ctypes import c_float
import json
import math
from pathlib import Path
from statistics import fmean

from common import (checkpoint_csv, check_storage, environment, finish_campaign, finish_trial,
                    get_sizes, load_config, probe, run_command, start_campaign, summarize, write_csv)
from compare import command
from estimate_storage import sample_count, snapshot_storage_bytes


DT_FACTOR = 0.1  # seconds, dt = DT_FACTOR / N
TARGET_NODES = 19_000_000_000
BLUE, ORANGE, TEAL = "#185DA6", "#BC500B", "#00796E"
POLICIES = ("fixed_steps", "fixed_time")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tp1_reference(folder, config, info):
    """Require the same complete mesh sweep from one selected TP1 campaign."""
    original = read_json(folder / "config.json")
    machine = read_json(folder / "environment.json")
    for key in ("parameters", "sizes", "repetitions"):
        if original[key] != config[key]:
            raise ValueError(f"Configuration TP1 différente pour {key}")
    if get_sizes(original) != get_sizes(config):
        raise ValueError("Tailles intermédiaires différentes entre TP1 et TP2")
    for key in ("machine", "execution_space", "gpu", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "build"):
        if machine.get(key) != info.get(key):
            raise ValueError(f"Environnement TP1 différent pour {key}")
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    results = {}
    for case, n in get_sizes(config):
        trials = [r for r in rows if r["size"] == case and int(r["elements"]) == n]
        if sorted(int(r["repeat"]) for r in trials) != list(range(1, config["repetitions"] + 1)):
            raise ValueError(f"Répétitions TP1 incomplètes pour {case}")
        times = [float(r["compute_seconds"]) for r in trials]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"Temps TP1 invalide pour {case}")
        results[n] = summarize(times)
    return results


def plan(config):
    params = config["parameters"]
    if params["order"] != 2:
        raise ValueError("Le modèle CFL est établi pour le SEM d'ordre 2")
    k = params["snap-time-interval"]
    period = k * params["dt"]
    for case, n in get_sizes(config):
        dt = DT_FACTOR / n
        # Same spacing, wave speed and safety factor as the Cartesian solver.
        spacing = min(params[key] for key in ("lx", "ly", "lz")) / (2 * n)
        limit = 0.5 * spacing / (1.73 * 1500)
        if dt > limit or params["dt"] > limit:
            raise ValueError(f"{case} : pas de temps supérieur au critère CFL du solveur")
        physical_k = round(period / dt)
        if physical_k < 1 or not math.isclose(physical_k * dt, period):
            raise ValueError(f"{case} : impossible de conserver {period:g} s avec un intervalle entier")
        steps = sample_count({**params, "dt": dt})
        if not steps:
            raise ValueError(f"{case} : durée inférieure au pas de temps")
        nodes = (2 * n + 1) ** 3
        for policy, interval in zip(POLICIES, (k, physical_k)):
            count = len(range(0, steps, interval))
            yield dict(case=case, elements=n, nodes=nodes, policy=policy,
                       dt_seconds=dt, cfl_limit_seconds=limit, sample_count=steps,
                       snapshot_interval=interval, snapshot_count=count,
                       predicted_bytes=snapshot_storage_bytes(nodes, count))


def measure(config, spec, directory):
    check_storage(config, spec["predicted_bytes"])
    directory.mkdir()
    params = {**config["parameters"], "dt": spec["dt_seconds"]}
    args = command({**config, "parameters": params}, spec["elements"], "snapshots",
                   "ad-hoc", spec["snapshot_interval"], None)
    run_command([*args, "--fsync-outputs"], directory, "simulation")
    sim = read_json(directory / "metrics.json")["simulation"]
    expected = {"outputs": "snapshots", "receiver_count": 0, "node_count": spec["nodes"],
                "fsync_outputs": True,
                "dt_seconds": c_float(spec["dt_seconds"]).value,
                **{k: spec[k] for k in ("sample_count", "snapshot_interval", "snapshot_count")}}
    for key, value in expected.items():
        if sim[key] != value:
            raise ValueError(f"{directory} : {key} = {sim[key]}, attendu {value}")
    folder = directory / "snapshots"
    # Check every file before cleanup, outside the C++ timers.
    steps = range(0, sim["sample_count"], sim["snapshot_interval"])
    sizes = [(folder / f"snapshot_{i}.bin").stat().st_size for i in steps]
    mesh = (folder / "mesh.bin").stat().st_size
    total = mesh + sum(sizes)
    if (len(list(folder.glob("snapshot_*.bin"))) != len(steps) or
            set(sizes) != {4 * spec["nodes"]} or total != spec["predicted_bytes"]
            or round(sim["snapshot_mb"] * 1e6) != total or round(sim["mesh_mb"] * 1e6) != mesh):
        raise ValueError(f"Volume incohérent dans {directory}")
    times = {key: sim[key] for key in ("compute_seconds", "snapshot_write_seconds",
                                       "mesh_write_seconds", "snapshot_fsync_seconds",
                                       "mesh_fsync_seconds", "total_seconds")}
    times["pressure_write_seconds"] = times["snapshot_write_seconds"] - times["mesh_write_seconds"]
    if not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times.values()):
        raise ValueError(f"Chronométrage invalide dans {directory}")
    times["snapshot_persistence_seconds"] = times["snapshot_write_seconds"] + times["snapshot_fsync_seconds"]
    times["mesh_persistence_seconds"] = times["mesh_write_seconds"] + times["mesh_fsync_seconds"]
    times["pressure_persistence_seconds"] = times["snapshot_persistence_seconds"] - times["mesh_persistence_seconds"]
    if times["pressure_persistence_seconds"] <= 0:
        raise ValueError(f"Chronométrage de persistance invalide dans {directory}")
    return {**spec, **times, "dt_seconds": sim["dt_seconds"],
            "simulated_time_seconds": sim["simulated_time_seconds"],
            "output_interval_seconds": sim["snapshot_interval"] * sim["dt_seconds"],
            "snapshot_bytes": sizes[0], "mesh_bytes": mesh, "total_bytes": total}


def summarize_runs(records):
    groups = {}
    for row in records:
        groups.setdefault((row["elements"], row["policy"]), []).append(row)
    summary = []
    for trials in groups.values():
        for metric in ("compute_seconds", "snapshot_write_seconds", "mesh_write_seconds", "pressure_write_seconds",
                       "snapshot_fsync_seconds", "mesh_fsync_seconds", "snapshot_persistence_seconds",
                       "mesh_persistence_seconds", "pressure_persistence_seconds",
                       "total_seconds", "snapshot_bytes", "total_bytes"):
            summary.append({**{key: trials[0][key] for key in ("case", "elements", "policy")},
                            "metric": metric, "unit": "s" if metric.endswith("seconds") else "bytes",
                            **summarize(r[metric] for r in trials)})
    return summary


def fit_power_law(sizes, values):
    """Least squares for log(y) = alpha * log(N) + b, with equal weight per mesh."""
    if (len(sizes) != len(values) or len(set(sizes)) < 2 or
            any(v <= 0 or not math.isfinite(v) for series in (sizes, values) for v in series)):
        raise ValueError("Régression log-log : tailles distinctes et valeurs positives finies requises")
    x, y = list(map(math.log, sizes)), list(map(math.log, values))
    x_mean, y_mean = fmean(x), fmean(y)
    dx = [v - x_mean for v in x]
    dy = [v - y_mean for v in y]
    alpha = math.fsum(a * b for a, b in zip(dx, dy)) / math.fsum(a * a for a in dx)
    residual = math.fsum((b - alpha * a)**2 for a, b in zip(dx, dy))
    variation = math.fsum(b * b for b in dy)
    # R² is undefined if all observations have the same value.
    return alpha, 1 - residual / variation if variation else None


def scaling_exponents(baseline, medians):
    ns = sorted(baseline)
    for metric, policy, theory in (
        ("snapshot_bytes", "fixed_steps", 3),
        ("compute_seconds", "tp1_fixed_dt", 3),
        ("compute_seconds", "fixed_steps", 4),
        ("total_bytes", "fixed_steps", 4),
        ("total_bytes", "fixed_time", 3),
    ):
        values = [baseline[n]["median"] if policy == "tp1_fixed_dt" else medians[n, policy, metric] for n in ns]
        alpha, r2 = fit_power_law(ns, values)
        yield dict(metric=metric, policy=policy, theoretical_exponent=theory,
                   measured_exponent=alpha, r2_log_log=r2, points=len(ns), n_min=ns[0], n_max=ns[-1])


def extrapolate(config, large, times):
    """Equivalent cubic mesh. An ideal physical clock can fall between two steps."""
    n = (TARGET_NODES ** (1 / 3) - 1) / 2
    params = config["parameters"]
    dt = DT_FACTOR / n
    steps = int(params["timemax"] / dt)
    k = params["snap-time-interval"]
    period = k * params["dt"]
    for policy in POLICIES:
        ref = large[policy]
        count = len(range(0, steps, k)) if policy == "fixed_steps" else math.ceil(params["timemax"] / period)
        total = snapshot_storage_bytes(TARGET_NODES, count)
        # Separate the one-off XYZ write from the pressure stream.
        compute = times[ref["elements"], policy, "compute_seconds"]
        write = times[ref["elements"], policy, "pressure_persistence_seconds"]
        mesh = times[ref["elements"], policy, "mesh_persistence_seconds"]
        rate = ref["nodes"] * ref["sample_count"] / compute
        mesh_rate = ref["mesh_bytes"] / mesh
        field_rate = (ref["total_bytes"] - ref["mesh_bytes"]) / write
        yield dict(policy=policy, nodes=TARGET_NODES, equivalent_n=n, dt_seconds=dt,
                   sample_count=steps, output_interval_seconds=k * dt if policy == "fixed_steps" else period,
                   snapshot_count=count, snapshot_bytes=4 * TARGET_NODES, mesh_bytes=12 * TARGET_NODES,
                   total_bytes=total, L_node_steps_per_second=rate, L_mesh_bytes_per_second=mesh_rate,
                   L_pressure_bytes_per_second=field_rate, estimated_compute_seconds=TARGET_NODES * steps / rate,
                   estimated_persistence_seconds=12 * TARGET_NODES / mesh_rate + 4 * TARGET_NODES * count / field_rate,
                   assumption="Constant L rates with fsync; no communication or memory model")


def plot(config, results, summary, baseline, exponents, figures, plt):
    import matplotlib.ticker as ticker

    ns = sorted(baseline)
    params = config["parameters"]
    k = params["snap-time-interval"]
    period_ms = 1000 * k * params["dt"]
    series = {policy: [results[n, policy] for n in ns] for policy in POLICIES}
    alpha = {(r["metric"], r["policy"]): r["measured_exponent"] for r in exponents}
    stats = {(row["elements"], row["policy"], row["metric"]): row for row in summary}

    def panel(title, ylabel):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        fig.suptitle(title, fontsize=15, weight="bold")
        ax.set(xlabel="Éléments par direction (N)", ylabel=ylabel)
        ax.set(xscale="log", yscale="log")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
        ax.set_xticks(ns, labels=[str(n) for n in ns])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y", color="#DAE1EA", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.08, y=.12)
        return fig, ax

    def save(fig, ax, name):
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1),
                  fontsize=10, ncol=2, columnspacing=1.4, handletextpad=.5)
        fig.savefig(figures / name)
        plt.close(fig)

    fig, ax = panel("Temps de calcul selon le maillage", "Temps (s)")
    for policy, rows, color, marker, label, power in (
        ("tp1_fixed_dt", [baseline[n] for n in ns], TEAL, "D", "Δt fixe · TP1 avec récepteurs", 3),
        ("fixed_steps", [stats[n, "fixed_steps", "compute_seconds"] for n in ns],
         BLUE, "o", "Δt ∝ 1/N · TP2", 4),
    ):
        values = [r["median"] for r in rows]
        slope = alpha["compute_seconds", policy]
        ax.errorbar(ns, values, yerr=[[v - r["min"] for v, r in zip(values, rows)],
                                      [r["max"] - v for v, r in zip(values, rows)]],
                    fmt=marker, capsize=3, color=color, label=f"{label} · α = {slope:.2f}", zorder=3)
        large = config["sizes"]["L"]
        anchor = values[ns.index(large)]
        ax.plot(ns, [anchor * (n / large) ** power for n in ns],
                "--", color=color, label="Modèle N³" if power == 3 else "Modèle N⁴")
    save(fig, ax, "computational_scaling.pdf")

    fig, ax = panel("Volume écrit avec le maillage", "Volume (Mo)")
    for policy, color, marker, label in (
        ("fixed_steps", BLUE, "o", f"Tous les {k} pas"),
        ("fixed_time", ORANGE, "s", f"Toutes les {period_ms:g} ms"),
    ):
        rows = series[policy]
        ax.plot(ns, [r["predicted_bytes"] / 1e6 for r in rows], "--", color=color)
        slope = alpha["total_bytes", policy]
        ax.scatter(ns, [r["total_bytes"] / 1e6 for r in rows], s=52, marker=marker,
                   facecolors="none" if policy == "fixed_time" else color, edgecolors=color,
                   label=f"{label} · α = {slope:.2f}", zorder=3)
    ax.plot([], [], "--", color="#616D81", label="Modèle")
    save(fig, ax, "output_frequency.pdf")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    rows = series["fixed_steps"]
    grid = [ns[0] + i * (ns[-1] - ns[0]) / 100 for i in range(101)]
    axes[0].plot(grid, [1000 * DT_FACTOR / n for n in grid], color=BLUE, linewidth=2)
    axes[0].scatter(ns, [1000 * r["dt_seconds"] for r in rows], color=BLUE, label="Δt utilisé")
    axes[0].plot(grid, [1000 * rows[0]["cfl_limit_seconds"] * ns[0] / n for n in grid],
                 "--", color="#616D81", label="Limite CFL du code")
    axes[0].axhline(1000 * params["dt"], color=TEAL, linestyle=":", label="Δt fixe · TP1")
    axes[1].plot(ns, [r["sample_count"] for r in rows], "o-", color=BLUE, linewidth=2,
                 label="Δt ∝ 1/N · TP2")
    axes[1].axhline(sample_count(params), color=TEAL, linestyle=":", label="Δt fixe · TP1")
    for ax, label in zip(axes, ("Pas de temps (ms)", "Nombre de pas")):
        ax.set(xlabel="Éléments par direction (N)", ylabel=label)
        ax.set_xticks(ns)
        ax.legend(frameon=False, fontsize=10)
        ax.grid(axis="y", color="#DAE1EA", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.08, y=.12)
        ax.set_ylim(bottom=0)
    fig.suptitle("Pas de temps et raffinement du maillage", fontsize=15, weight="bold")
    fig.savefig(figures / "cfl_scaling.pdf")
    plt.close(fig)


def run(config, tp1, plt):
    trials = list(plan(config))
    repeats = config["repetitions"]
    if repeats < 5:
        raise ValueError("L'étude CFL demande au moins cinq répétitions par configuration")
    if "--fsync-outputs" not in (probe(config["executable"], "--help") or ""):
        raise ValueError("Recompiler semproxy pour disposer de --fsync-outputs")
    info = environment(config, Path(config["storage"]["directory"]))
    baseline = tp1_reference(tp1, config, info)
    info.update(tp1_directory=str(tp1),
                tp1_compute_median_seconds={n: row["median"] for n, row in baseline.items()},
                timing="Chronomètres C++ de metrics.json, hors validation et figures.",
                cache_policy="Écritures synchronisées (fsync). Aucune relecture des pressions.",
                dt_factor=DT_FACTOR, reference_size="L", target_nodes=TARGET_NODES,
                extrapolation="Débits du cas L supposés constants, hors communications et limites mémoire.")
    peak = max(t["predicted_bytes"] for t in trials)
    written = repeats * sum(t["predicted_bytes"] for t in trials)
    print(f"{len(trials)*repeats} simulations, {written / 1e9:.3f} Go d'écritures cumulées, "
          f"pic brut prévu {peak / 1e9:.3f} Go.", flush=True)
    output, work = start_campaign("scalability-model", {**config, "scalability_trials": trials}, peak, info)
    env_path = output / "environment.json"
    saved_info = read_json(env_path)
    saved_info["filesystem_df"] = probe("df", "-T", str(work))
    env_path.write_text(json.dumps(saved_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records = []
    for index in range(0, len(trials), 2):
        pair = trials[index:index+2]
        for repeat in range(1, repeats + 1):
            for spec in (pair if repeat % 2 else reversed(pair)):
                label = f"{spec['case']}-n{spec['elements']}-{spec['policy']}-run{repeat:02d}"
                print(label, flush=True)
                directory = work / label
                row = measure(config, spec, directory)
                records.append({**row, "repeat": repeat})
                checkpoint_csv(output / "runs.csv", records)
                finish_trial(directory, output)
    summary = summarize_runs(records)
    write_csv(output / "summary.csv", summary)
    times = {(r["elements"], r["policy"], r["metric"]): r["median"] for r in summary}
    exponents = list(scaling_exponents(baseline, times))
    write_csv(output / "scaling_exponents.csv", exponents)
    results = {(r["elements"], r["policy"]): r for r in records}
    large = {p: results[config["sizes"]["L"], p] for p in POLICIES}
    write_csv(output / "extrapolation.csv", list(extrapolate(config, large, times)))
    plot(config, results, summary, baseline, exponents, output / "figures", plt)
    finish_campaign(output, work, len(trials) * repeats)
    print(f"Résultats dans {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tp1", type=Path, help="Dossier de la campagne TP1 sur la même machine")
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        run(load_config(Path(__file__).with_name("config.json")), args.tp1.resolve(), plt)
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
