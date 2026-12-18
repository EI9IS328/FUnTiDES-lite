#!/usr/bin/env python3
"""Measure the cost of generating P3 and P6 images during the simulation."""

import argparse
from ctypes import c_float
import json
from pathlib import Path
import subprocess
import tempfile

from common import (CASES, PROJECT_ROOT, check_storage, environment, finish_campaign,
                    finish_trial, load_config, run_command, start_campaign, summarize, write_csv)
from compare import number
from estimate_storage import sample_count


SETTINGS = {"none": [], "p6": ["--is-slices", "--ppm-format", "p6"],
            "p3": ["--is-slices", "--ppm-format", "p3"]}
PIXELS = 512 * 512
PPM_DIMENSIONS = b"\n512 512\n255\n"
MAX_PPM_BYTES = 2 + len(PPM_DIMENSIONS) + 12 * PIXELS + 512


def measure(config, size, setting, directory, steps):
    params = config["parameters"]
    check_storage(config, MAX_PPM_BYTES * len(steps) if setting != "none" else 0)
    directory.mkdir()
    command = [config["executable"], "--outputs", "snapshots", "--mode", "ad-hoc",
               "--mesh", "cartesian", "--method", "sem", "--implem", "makutu",
               "--ex", str(size), "--ey", str(size), "--ez", str(size),
               "--slice-plane", "xy", "--snap-folder", "slices"]
    for key, value in params.items():
        command.extend([f"--{key}", str(value)])
    run_command(command + SETTINGS[setting], directory, "simulation")

    sim = json.loads((directory / "metrics.json").read_text())["simulation"]
    expected = {"outputs": "snapshots", "receiver_count": 0, "sample_count": steps.stop,
                "snapshot_interval": steps.step, "snapshot_count": 0,
                "node_count": (params["order"] * size + 1)**3, "order": params["order"],
                "dt_seconds": c_float(params["dt"]).value}
    for key, value in expected.items():
        if sim[key] != value:
            raise ValueError(f"{directory} : {key} = {sim[key]}, attendu {value}")

    folder = directory / "slices"
    frames = [folder / f"slice_{step}.ppm" for step in steps] if setting != "none" else []
    if (set(folder.iterdir()) if folder.is_dir() else set()) != set(frames):
        raise ValueError(f"Images manquantes ou inattendues dans {directory}")
    volume = 0
    if frames:
        magic = setting.upper().encode()
        header = magic + PPM_DIMENSIONS
        for path in frames:
            with path.open("rb") as stream:
                if stream.read(len(header)) != header:
                    raise ValueError(f"En-tête PPM incorrect dans {path}")
            size_bytes = path.stat().st_size
            if (size_bytes <= len(header) or
                    (setting == "p6" and size_bytes != len(header) + 3 * PIXELS)):
                raise ValueError(f"Taille d'image incorrecte dans {path}")
            volume += size_bytes
    total = number(sim["total_seconds"], "total_seconds")
    production = number(sim["snapshot_write_seconds"], "snapshot_write_seconds")
    if (round(sim["snapshot_mb"] * 1e6) != volume or total <= 0
            or (production > 0) != bool(frames)):
        raise ValueError(f"Métriques PPM incohérentes dans {directory}")

    for path in frames:
        path.unlink()
    if folder.is_dir():
        folder.rmdir()
    return dict(total_seconds=total, compute_seconds=number(sim["compute_seconds"], "compute_seconds"),
                production_seconds=production, volume_mb=volume / 1e6, images=len(frames))


def summarize_trials(trials):
    for setting, rows in trials.items():
        metrics = {key: [row[key] for row in rows] for key in
                   ("total_seconds", "compute_seconds", "production_seconds", "volume_mb")}
        metrics["overhead_pct"] = [
            100 * (row["total_seconds"] / base["total_seconds"] - 1)
            for row, base in zip(rows, trials["none"])
        ]
        if setting != "none":
            for key, label in (("volume_mb", "size_ratio_vs_p6"),
                               ("production_seconds", "production_ratio_vs_p6")):
                metrics[label] = [row[key] / p6[key] for row, p6 in zip(rows, trials["p6"])]
        for metric, values in metrics.items():
            yield dict(size=rows[0]["size"], setting=setting, metric=metric, **summarize(values))


def plot_summary(summary, sizes, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fig.suptitle("Coupes PPM produites sur l’hôte pendant la simulation")
    for ax, metric, ylabel in zip(axes, ("volume_mb", "production_seconds", "overhead_pct"),
                                 ("Volume (Mo)", "Production des images (s)", "Surcoût total (%)")):
        for setting, style, color in (("p3", "o-", "#2878b5"), ("p6", "s--", "#d66a14")):
            rows = [row for row in summary if row["setting"] == setting and row["metric"] == metric]
            values = [row["median"] for row in rows]
            ax.plot(sizes, values, style, color=color, label=setting.upper())
            ax.fill_between(sizes, [r["min"] for r in rows], [r["max"] for r in rows],
                            color=color, alpha=.16, linewidth=0)
        ax.set(xlabel="Éléments par direction N", ylabel=ylabel, xticks=sizes)
        if metric == "overhead_pct":
            ax.axhline(0, color="0.5", linewidth=0.8)
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False)
    fig.savefig(target)
    plt.close(fig)


def run(config, sizes, out):
    help_text = subprocess.check_output([config["executable"], "--help"], text=True)
    if "--ppm-format" not in help_text:
        raise ValueError("Recompiler semproxy avec --ppm-format")
    params = config["parameters"]
    steps = range(0, sample_count(params), params["snap-time-interval"])
    peak = MAX_PPM_BYTES * len(steps)
    info = environment(config, config["storage"]["directory"])
    info["timing"] = ("Production sur l'hôte : sélection et extraction de coupe, rééchantillonnage, "
                      "colorisation, encodage et écriture jusqu'à fermeture du fichier, sans fsync. "
                      "Surcoût total calculé par paire face à la simulation sans sortie.")
    if out is None:
        output, work = start_campaign("tp3-ppm", config, peak, info)
    else:
        storage = check_storage(config, peak)
        output = out.resolve()
        output.mkdir(parents=True)
        (output / "figures").mkdir()
        work = Path(tempfile.mkdtemp(prefix=output.name + "-", dir=storage))
        for name, data in (("config.json", config),
                           ("environment.json", dict(info, work_directory=str(work)))):
            (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    records, summary = [], []
    for size in sizes:
        trials = {setting: [] for setting in SETTINGS}
        for rep in range(1, config["repetitions"] + 1):
            order = tuple(SETTINGS) if rep % 2 else tuple(reversed(SETTINGS))
            for setting in order:
                print(f"N={size} · {setting} · essai {rep}/{config['repetitions']}", flush=True)
                directory = work / f"n{size}-{setting}-run{rep:02d}"
                values = measure(config, size, setting, directory, steps)
                row = dict(size=size, setting=setting, repeat=rep, **values)
                finish_trial(directory, output)
                records.append(row)
                trials[setting].append(row)
                write_csv(output / "runs.csv", records)
        summary.extend(summarize_trials(trials))
        write_csv(output / "summary.csv", summary)
    plot_summary(summary, sizes, output / "figures/ppm_formats.svg")
    finish_campaign(output, work, len(sizes) * len(SETTINGS) * config["repetitions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", help="Tailles S, M et L par défaut")
    parser.add_argument("--reps", type=int)
    parser.add_argument("--interval", type=int)
    parser.add_argument("--timemax", type=float)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--out", type=Path, help="Nouveau dossier de résultats")
    args = parser.parse_args()
    try:
        default = PROJECT_ROOT / "scripts/benchmarks/config.json"
        config = load_config(default, check_executable=args.exe is None)
        if args.exe is not None:
            config["executable"] = str(args.exe.resolve())
        sizes = sorted(args.sizes or [config["sizes"][case] for case in CASES])
        if sizes[0] <= 0 or len(sizes) != len(set(sizes)):
            raise ValueError("Les tailles doivent être positives et distinctes")
        if args.reps is not None:
            config["repetitions"] = args.reps
        if config["repetitions"] < 2:
            raise ValueError("Au moins deux répétitions sont nécessaires")
        for key, value in (("snap-time-interval", args.interval), ("timemax", args.timemax), ("dt", args.dt)):
            if value is not None:
                config["parameters"][key] = value
        params = config["parameters"]
        if params["snap-time-interval"] <= 0 or sample_count(params) <= 0:
            raise ValueError("Cadence positive et au moins un pas simulé requis")
        config["ppm_sizes"] = sizes
        run(config, sizes, args.out)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
