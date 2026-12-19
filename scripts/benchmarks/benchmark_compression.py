#!/usr/bin/env python3
"""TP3 compression timings. Run benchmark_compression.py with config.json.

All sizes use the same nine field settings. S/M/L also compare receiver
signals. Quality comparisons use separate runs, outside this timing campaign.
"""

import argparse
import csv
from ctypes import c_float
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (CASES, environment, finish_campaign, get_sizes, load_config,
                    run_command, start_campaign, summarize, write_csv)
from estimate_storage import count_receivers, sample_count


FIELDS = {
    "none": [],
    "raw": ["--is-snapshots"],
    "raw_rle": ["--rle"],
    "q8": ["--quantize-bits", "8"],
    "q8_rle": ["--quantize-bits", "8", "--rle"],
    "q8_adaptive": ["--quantize-bits", "8", "--rle", "--rle-adaptive"],
    "q16": ["--quantize-bits", "16"],
    "q16_rle": ["--quantize-bits", "16", "--rle"],
    "q16_adaptive": ["--quantize-bits", "16", "--rle", "--rle-adaptive"],
}
SIGNALS = {"sismo_raw": [], "sismo_rle": ["--sismos-rle-only"]}


def measure_signals(folder, sim, rle, compressed):
    receivers, samples = sim["receiver_count"], sim["sample_count"]
    pressures = 4 * samples * receivers
    raw = 8 + pressures + 4 * samples
    path = folder / ("rle/sismos.rle" if compressed else "sismos.bin")
    size = path.stat().st_size
    with path.open("rb") as stream:
        if struct.unpack("=ii", stream.read(8)) != (receivers, samples):
            raise ValueError(f"Dimensions incorrectes dans {path}")
        if compressed:
            if struct.unpack("=f", stream.read(4))[0] != sim["dt_seconds"]:
                raise ValueError(f"Pas de temps incorrect dans {path}")
            for _ in range(receivers):
                runs, = struct.unpack("=Q", stream.read(8))
                if not 0 < runs <= samples:
                    raise ValueError(f"Nombre de séquences incorrect dans {path}")
                block = stream.read(8 * runs)
                if len(block) != 8 * runs:
                    raise ValueError(f"Bloc RLE tronqué dans {path}")
                length = 0
                for pressure, count in struct.iter_unpack("=fI", block):
                    if not count or not math.isfinite(pressure):
                        raise ValueError(f"Séquence RLE invalide dans {path}")
                    length += count
                if length != samples:
                    raise ValueError(f"Signal incomplet dans {path}")
            if (stream.tell() != size or rle["sismogram_header_bytes"] != 12
                    or round(rle["sismogram_raw_file_mb"] * 1e6) != raw
                    or round(rle["sismogram_raw_mb"] * 1e6) != pressures
                    or round(rle["sismogram_mb"] * 1e6) != size
                    or sim["sismogram_mb"] or sim["sismogram_write_seconds"]):
                raise ValueError(f"Mesures RLE incohérentes dans {folder}")
        elif size != raw or round(sim["sismogram_mb"] * 1e6) != size:
            raise ValueError(f"Volume brut incorrect dans {folder}")
        else:
            for i, row in enumerate(struct.iter_unpack(f"={receivers + 1}f", stream.read())):
                if row[0] != c_float((i + 1) * sim["dt_seconds"]).value or not all(map(math.isfinite, row)):
                    raise ValueError(f"Échantillon invalide dans {path}")
    # File gain includes implicit times. Only the signal gain isolates RLE.
    return [path], [], dict(file_bytes=size, pressure_bytes=size - 12 if compressed else pressures,
                            prepare_s=rle.get("sismogram_prepare_seconds", 0),
                            encode_s=rle.get("sismogram_encode_seconds", 0),
                            write_s=sim["sismogram_write_seconds"] + rle.get("sismogram_write_seconds", 0))


def measure_fields(folder, sim, q, rle, setting, steps, *, raw_reference=False):
    nodes = sim["node_count"]
    raw_rle = setting == "raw_rle"
    mesh_bytes = 12 * nodes if setting not in ("none", "raw_rle") else 0
    files, details = [], []
    if mesh_bytes:
        mesh = folder / "snapshots/mesh.bin"
        if mesh.stat().st_size != mesh_bytes:
            raise ValueError(f"Maillage incomplet dans {folder}")
        files.append(mesh)
    if round(sim["mesh_mb"] * 1e6) != mesh_bytes:
        raise ValueError(f"Volume du maillage incorrect dans {folder}")

    extension = "rle" if raw_rle else "qbin" if q else "bin"
    base = folder / ("rle" if raw_rle else "snapshots")
    if q or raw_rle:
        report = base / ("rle_snapshots.csv" if raw_rle else "quantized_snapshots.csv")
        with report.open(newline="") as source:
            details = list(csv.DictReader(source))
        files.append(report)
        if [int(row["timestep"]) for row in details] != list(steps):
            raise ValueError(f"Instants incomplets dans {report}")
    if q and (q["bits"] != int(setting.split("_")[0][1:]) or q["snapshot_count"] != len(steps)
              or q["rle_adaptive"] != setting.endswith("adaptive") or q["rle"] != bool(rle)):
        raise ValueError(f"Quantification incorrecte dans {folder}")

    volume, series = 0, []
    for i, step in enumerate(steps):
        if raw_reference:
            reference = base / f"snapshot_{step}.bin"
            if reference.stat().st_size != 4 * nodes:
                raise ValueError(f"Taille du champ brut incorrecte dans {reference}")
            files.append(reference)
        path = base / f"snapshot_{step}.{extension}"
        size = path.stat().st_size
        files.append(path)
        # Compare RLE to the same precision, including the 10-byte qbin header.
        plain = 10 + nodes * (q["bits"] // 8) if q else 4 * nodes
        encoded, runs = raw_rle, 0
        if details:
            row = details[i]
            if int(row["values"]) != nodes or int(row["file_bytes" if q else "rle_bytes"]) != size:
                raise ValueError(f"CSV incohérent pour {path}")
            runs = int(row["runs"])
            if q:
                encoded = row["encoding"] == "rle"
                if (int(row["bits"]) != q["bits"] or row["encoding"] not in ("plain", "rle")
                        or (not q["rle_adaptive"] and encoded != q["rle"])
                        or (q["rle_adaptive"] and size > plain)):
                    raise ValueError(f"Encodage incorrect dans {path}")
            if encoded and not 0 < runs <= nodes:
                raise ValueError(f"Nombre de séquences incorrect dans {path}")
        expected = plain
        if encoded:
            expected = 18 + runs * (4 + q["bits"] // 8) if q else 8 + runs * 8
        if size != expected:
            raise ValueError(f"Taille incorrecte dans {path}")
        volume += size
        series.append(dict(step=step, time_s=(step + 1) * sim["dt_seconds"], file_bytes=size,
                           encoded=int(encoded), ratio_float32=4 * nodes / size, ratio_same_bits=plain / size))
    reference_bytes = 4 * nodes * len(steps) if raw_reference else 0
    if (round((sim["snapshot_mb"] + rle.get("snapshot_mb", 0)) * 1e6) != volume + mesh_bytes + reference_bytes
            or rle.get("snapshot_count", 0) != (len(steps) if raw_rle else 0)
            or (q and (q["snapshot_bytes"] != volume
                       or q["rle_used_count"] != sum(s["encoded"] for s in series)))):
        raise ValueError(f"Volume ou nombre de sorties incorrect dans {folder}")
    return files, series, dict(file_bytes=volume + mesh_bytes, pressure_bytes=volume,
                               prepare_s=rle.get("copy_seconds", 0),
                               encode_s=q.get("rle_encode_seconds", rle.get("encode_seconds", 0)),
                               write_s=sim["snapshot_write_seconds"] + rle.get("write_seconds", 0))


def simulate(config, folder, size, setting, receivers, *, raw_reference=False):
    params = config["parameters"]
    signals = setting in SIGNALS
    flags = (SIGNALS if signals else FIELDS)[setting]
    if raw_reference:
        if setting not in ("q8", "q16"):
            raise ValueError("La référence brute accompagne uniquement la quantification simple")
        flags = [*flags, "--quantization-reference"]
    kind = "sismograms" if signals else "snapshots"
    args = [config["executable"], "--mode", "ad-hoc", "--outputs", kind,
            "--ex", str(size), "--ey", str(size), "--ez", str(size),
            "--snap-folder", "snapshots", "--mesh", "cartesian", "--method", "sem", "--implem", "makutu"]
    for key, value in params.items():
        args.extend([f"--{key}", str(value)])
    if signals:
        args.extend(["--recepteur", str(receivers)])
    folder.mkdir()
    run_command(args + flags, folder, "simulation")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    sim, q, rle = report["simulation"], report.get("quantization", {}), report["rle"] or {}
    n = sample_count(params)
    k = params["snap-time-interval"]
    steps = range(0, n, k) if not signals and setting != "none" else range(0)
    expected = dict(outputs=kind, node_count=(size * params["order"] + 1)**3, order=params["order"],
                    sample_count=n, snapshot_interval=k, snapshot_count=len(steps),
                    dt_seconds=c_float(params["dt"]).value,
                    receiver_count=count_receivers(receivers) if signals else 0)
    if (any(sim[key] != value for key, value in expected.items()) or report["in_situ"] is not None
            or bool(q) != setting.startswith("q")
            or bool(rle) != ("--rle" in flags or "--sismos-rle-only" in flags)):
        raise ValueError(f"Paramètres ou options incorrects dans {folder}")
    if signals:
        files, series, values = measure_signals(folder, sim, rle, setting == "sismo_rle")
    else:
        files, series, values = measure_fields(folder, sim, q, rle, setting, steps,
                                               raw_reference=raw_reference)
    values.update(total_s=sim["total_seconds"], compute_s=sim["compute_seconds"],
                  mesh_write_s=sim["mesh_write_seconds"], quantize_s=q.get("quantize_seconds", 0))
    if not all(math.isfinite(v) and v >= 0 for v in values.values()) or not values["total_s"]:
        raise ValueError(f"Mesures invalides dans {folder}")
    return files, series, values


def archive(folder, output, files):
    # Only delete recognized outputs of this successful trial, after archiving.
    files += [folder / "metrics.json", folder / "simulation.log"]
    actual = list(folder.rglob("*"))
    if (any(p.is_symlink() for p in actual)
            or {p for p in actual if p.is_file()} != set(files)):
        raise ValueError(f"Fichiers inattendus, nettoyage refusé dans {folder}")
    target = output / folder.name
    target.mkdir()
    for path in files:
        if path.suffix in (".json", ".csv"):
            shutil.copyfile(path, target / ("fields.csv" if path.suffix == ".csv" else path.name))
    for path in files:
        path.unlink()
    for path in (folder / "snapshots", folder / "rle", folder):
        if path.is_dir():
            path.rmdir()


def paired_rows(group):
    # Pair within the same repetition before computing medians and quartiles.
    baseline = group["none"]["total_s"]
    for setting, row in group.items():
        row["overhead_pct"] = 100 * (row["total_s"] / baseline - 1)
        if setting == "none":
            continue
        raw = group["sismo_raw" if setting in SIGNALS else "raw"]
        row["pressure_ratio"] = raw["pressure_bytes"] / row["pressure_bytes"]
        # Raw float RLE doesn't write a mesh. Only compare pressure files for it.
        if setting != "raw_rle":
            row["file_ratio"] = raw["file_bytes"] / row["file_bytes"]
            row["total_saved_s"] = raw["total_s"] - row["total_s"]
        write_saved = (raw["write_s"] - raw["mesh_write_s"]) - (row["write_s"] - row["mesh_write_s"])
        row["write_saved_s"] = write_saved
        row["net_saved_s"] = write_saved - row["prepare_s"] - row["quantize_s"] - row["encode_s"]


def summary_rows(records):
    groups = {}
    for row in records:
        for metric, value in row.items():
            if metric not in ("case", "size", "repeat", "setting", "position"):
                groups.setdefault((row["case"], row["size"], row["setting"], metric), []).append(value)
    return [dict(case=case, size=n, setting=setting, metric=metric, **summarize(values))
            for (case, n, setting, metric), values in groups.items()]


def plot_results(summary, series, figures):
    data = {(r["size"], r["setting"], r["metric"]): r for r in summary}
    sizes = sorted({r["size"] for r in summary})
    reference = sorted({r["size"] for r in summary if r["case"] in CASES})
    colors = ("#48576b", "#2878b5", "#ce641c", "#12816b")
    styles = ("o-", "s--", "^-.", "D:")

    def finish(fig, filename):
        for ax in fig.axes:
            ax.grid(alpha=.22)
            ax.legend(frameon=False, fontsize=9)
        fig.savefig(figures / f"{filename}.pdf")
        plt.close(fig)

    for metric, title, ylabel, neutral in (
        ("pressure_ratio", "Réduction du volume des champs", "Octets float32 / octets écrits", 1),
        ("net_saved_s", "Écriture économisée moins coût de compression", "Gain médian hors maillage (s)", 0),
        ("overhead_pct", "Surcoût total face à la simulation sans sortie", "Surcoût médian (%)", 0),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        fig.suptitle(title)
        for ax, bits in zip(axes, (8, 16)):
            prefix = f"q{bits}"
            curves = [("raw", "Brut"), (prefix, "Quantifié"),
                      (prefix + "_rle", "Avec RLE"), (prefix + "_adaptive", "RLE adaptatif")]
            ax.axhline(neutral, color="#888888", lw=.9)
            for i, (setting, label) in enumerate(curves):
                rows = [data[n, setting, metric] for n in sizes]
                values = [row["median"] for row in rows]
                ax.plot(sizes, values, styles[i], color=colors[i], label=label, ms=4)
                if metric in ("net_saved_s", "overhead_pct"):
                    ax.errorbar(sizes, values,
                                yerr=[[v - r["min"] for v, r in zip(values, rows)],
                                      [r["max"] - v for v, r in zip(values, rows)]],
                                fmt="none", ecolor=colors[i], alpha=.55, elinewidth=.9, capsize=2)
            ax.set(title=f"Quantification {bits} bits", xlabel="Éléments par direction N",
                   ylabel=ylabel, xticks=sizes)
        finish(fig, f"compression_{metric}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained", sharey=True)
    fig.suptitle("Effet du RLE au cours de la propagation")
    axes[0].set_ylabel("Volume sans RLE / avec RLE")
    for ax, n in zip(axes, reference):
        ax.axhline(1, color="#888888", lw=.9)
        for i, (setting, label) in enumerate((("raw_rle", "float32"), ("q8_rle", "8 bits"), ("q16_rle", "16 bits"))):
            values = {}
            for row in series:
                if row["size"] == n and row["setting"] == setting:
                    values.setdefault(row["time_s"], []).append(row["ratio_same_bits"])
            times = sorted(values)
            ax.plot(times, [summarize(values[t])["median"] for t in times],
                    color=colors[i], label=label, lw=1.8)
        ax.set(title=f"N = {n}", xlabel="Temps simulé (s)", yscale="log")
    finish(fig, "rle_evolution")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    fig.suptitle("Sismogrammes · brut et RLE autonome")
    for ax, metrics, ylabel in (
        (axes[0], [("pressure_ratio", "Pressions"), ("file_ratio", "Fichiers complets")], "Octets bruts / encodés"),
        (axes[1], [("write_saved_s", "Écriture économisée"), ("net_saved_s", "Gain après compression")], "Gain médian (µs)"),
    ):
        ax.axhline(1 if ax is axes[0] else 0, color="#888888", lw=.9)
        for i, (metric, label) in enumerate(metrics):
            factor = 1e6 if metric.endswith("_s") else 1
            rows = [data[n, "sismo_rle", metric] for n in reference]
            values = [r["median"] * factor for r in rows]
            ax.bar([j + (i - .5) * .36 for j in range(len(reference))], values,
                   width=.36, color=colors[i + 1], label=label,
                   yerr=[[v - r["min"] * factor for v, r in zip(values, rows)],
                         [r["max"] * factor - v for v, r in zip(values, rows)]],
                   error_kw={"elinewidth": .8, "capsize": 2})
        ax.set_xticks(range(len(reference)), reference)
        ax.set(xlabel="Éléments par direction N", ylabel=ylabel)
    finish(fig, "compression_sismograms")


def run(config):
    help_text = subprocess.check_output([config["executable"], "--help"], text=True)
    if "--sismos-rle-only" not in help_text:
        raise ValueError("Recompiler semproxy avec --sismos-rle-only")
    params = config["parameters"]
    sizes = get_sizes(config, CASES)
    repetitions = config["repetitions"]
    steps = range(0, sample_count(params), params["snap-time-interval"])
    nodes = (params["order"] * sizes[-1][1] + 1)**3
    # Worst case: one run per node. The same workspace is reused sequentially.
    peak = max(len(steps) * (8 + 8 * nodes), 12 * nodes + len(steps) * (18 + 6 * nodes),
               12 + count_receivers(Path(config["receivers"])) * (8 + 8 * sample_count(params)))
    info = environment(config, config["storage"]["directory"])
    info.update(timing="Temps total C++ avec initialisation et finalisation, hors metrics.json. "
                       "Écritures jusqu’à close(), sans fsync. Validation et nettoyage hors mesure.",
                cache_policy="Sans purge du cache. Ordre alterné entre répétitions.",
                baseline="none = simulation sans sortie ni récepteur. Les signaux incluent l’interpolation.",
                pressure_ratio="Octets float32 / octets des champs hors maillage ou des signaux hors temps.",
                net_saved_s="Écriture économisée hors maillage moins préparation, quantification et RLE.",
                raw_rle="Le RLE float32 ne produit pas de maillage. Comparaison des pressions seules.")
    output, work = start_campaign("tp3-compression", config, peak, info)
    expected = repetitions * (len(sizes) * len(FIELDS) + len(CASES) * len(SIGNALS))
    records, series = [], []
    for case, size in sizes:
        settings = list(FIELDS) + (list(SIGNALS) if case in CASES else [])
        for repeat in range(1, repetitions + 1):
            order = settings if repeat % 2 else settings[::-1]
            group = {}
            for position, setting in enumerate(order, 1):
                print(f"{case} N={size} · essai {repeat}/{repetitions} · {setting}", flush=True)
                folder = work / f"{case}-n{size}-run{repeat:02d}-{setting}"
                files, points, values = simulate(config, folder, size, setting, output / "receivers.txt")
                key = dict(case=case, size=size, repeat=repeat, setting=setting)
                group[setting] = dict(**key, position=position, **values)
                series.extend({**key, **point} for point in points)
                archive(folder, output, files)
            paired_rows(group)
            records.extend(group.values())
            # Missing metrics (no output or no mesh) stay blank, never zero.
            columns = dict.fromkeys(k for row in records for k in row)
            write_csv(output / "runs.csv", [columns | row for row in records])
        write_csv(output / "per_field.csv", series)
        summary = summary_rows(records)
        write_csv(output / "summary.csv", summary)
    plot_results(summary, series, output / "figures")
    finish_campaign(output, work, expected)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    try:
        run(load_config(args.config))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, struct.error,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
