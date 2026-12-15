#!/usr/bin/env python3
"""Plot ad-hoc or in-situ pressure histograms with shared bin edges."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.snapshot_io import load_mesh, load_snapshot


def parse_bins(value):
    if value == "rice":
        return value
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("--bins attend 'rice' ou un entier positif") from None
    if count <= 0:
        raise argparse.ArgumentTypeError("--bins doit être strictement positif")
    return count


def shared_edges(minimum, maximum, sample_count, bins):
    """Select bins from the pooled count and range without pooling the arrays."""
    if bins == "rice":
        count = math.ceil(2 * np.cbrt(sample_count)) if minimum != maximum else 1
    else:
        count = bins
    # Passing an explicit count keeps NumPy from estimating it from two extrema.
    # NumPy also expands a constant range by +/- 0.5, avoiding zero-width bins.
    return validate_edges(np.histogram_bin_edges(np.array([minimum, maximum]), bins=count))


def validate_edges(values):
    edges = np.asarray(values, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.isfinite(edges)):
        raise ValueError("Il faut au moins deux bornes finies")
    with np.errstate(over="ignore"):
        widths = np.diff(edges)
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Les bornes doivent être strictement croissantes, avec des largeurs finies")
    return edges


def read_edges(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return validate_edges([float(line) for line in lines if line.strip()])


def write_edges(path, edges):
    with Path(path).open("x", encoding="utf-8") as output:
        np.savetxt(output, edges, fmt="%.17g")


def histogram_snapshot(step, time, node_count, widths, counts, below, above):
    counts = np.asarray(counts)
    if (counts.shape != widths.shape or counts.dtype.kind not in "iu" or np.any(counts < 0)
            or type(below) is not int or type(above) is not int or min(below, above) < 0):
        raise ValueError(f"Effectifs invalides au pas {step}")
    if (type(node_count) is not int or node_count <= 0 or not math.isfinite(time)
            or sum(map(int, counts)) + below + above != node_count):
        raise ValueError(f"Nombre de nœuds ou temps incohérent au pas {step}")
    # Normalize by all nodes, including those outside the plotted range.
    fraction = counts.astype(np.float64) / node_count
    with np.errstate(over="ignore"):
        density = fraction / widths
    if not np.all(np.isfinite(density)):
        raise ValueError(f"Densité non finie au pas {step} : vérifier les largeurs de classe")
    return {
        "timestep_index": step,
        "time_seconds": time,
        "counts": counts.tolist(),
        "below": below,
        "above": above,
        "density": density.tolist(),
        "density_integral": float(fraction.sum()),
    }


def analyze_histograms(directory, steps, dt, bins="rice", *, edges=None):
    """Retain one field at a time. Scan twice only when choosing the edges."""
    directory = Path(directory)
    steps = list(steps)
    if not steps or any(step < 0 for step in steps) or steps != sorted(set(steps)):
        raise ValueError("Les indices doivent être distincts, croissants et positifs ou nuls")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Le pas de temps doit être fini et strictement positif")
    times = [(step + 1) * dt for step in steps]
    if not all(math.isfinite(time) for time in times):
        raise ValueError("Les temps physiques doivent être finis")
    supplied_edges = edges is not None
    if supplied_edges:
        edges = validate_edges(edges)
    else:
        bins = parse_bins(bins)

    # Geometry is checked once; histogramming does not need its coordinates.
    node_count = len(load_mesh(directory / "mesh.bin"))
    paths = [directory / f"snapshot_{step}.bin" for step in steps]
    minimum, maximum = math.inf, -math.inf
    sample_count = node_count * len(steps)
    if not supplied_edges:
        for path in paths:
            pressures = load_snapshot(path, node_count)
            minimum = min(minimum, float(pressures.min()))
            maximum = max(maximum, float(pressures.max()))
            del pressures
        edges = shared_edges(minimum, maximum, sample_count, bins)
    widths = np.diff(edges)
    snapshots = []
    for step, time, path in zip(steps, times, paths):
        pressures = load_snapshot(path, node_count)
        counts, _ = np.histogram(pressures, bins=edges)
        below = above = 0
        if supplied_edges:
            minimum = min(minimum, float(pressures.min()))
            maximum = max(maximum, float(pressures.max()))
            # Compare against float64 arrays to preserve edge precision on NumPy 1.x.
            below = int(np.count_nonzero(pressures < edges[:1]))
            above = int(np.count_nonzero(pressures > edges[-1:]))
        snapshots.append(histogram_snapshot(step, time, node_count, widths, counts, below, above))
        del pressures

    report = histogram_report(edges, node_count, snapshots)
    report["snapshot_directory"] = str(directory.resolve())
    report["binning"].update(sample_count=sample_count, pressure_minimum=minimum,
                             pressure_maximum=maximum)
    if not supplied_edges:
        report["binning"]["method"] = "rice" if bins == "rice" else "fixed"
    return report


def histogram_report(edges, node_count, snapshots):
    return {
        "sampling": "equal_weight_per_node",
        "node_count": node_count,
        "binning": {
            "method": "provided",
            "bin_count": len(edges) - 1,
            "edges": edges.tolist(),
        },
        "display": {
            "x_scale": "symlog",
            "x_linthresh": float(np.diff(edges).min()),
            "y_scale": "log",
        },
        "snapshots": snapshots,
    }


def read_in_situ_histograms(path, steps):
    data = json.loads(path.read_text(encoding="utf-8"))["snapshots"]
    if not data or "histogram_edges" not in data:
        raise ValueError("Ce fichier ne contient pas d'histogrammes in-situ")
    edges = validate_edges(data["histogram_edges"])
    widths = np.diff(edges)
    rows = {row["timestep_index"]: row for row in data["per_snapshot"]}
    if not rows or len(rows) != len(data["per_snapshot"]):
        raise ValueError("Indices in-situ absents ou répétés")
    selected = sorted(rows) if steps is None else steps
    if any(step not in rows for step in selected):
        raise ValueError("Un pas demandé est absent des histogrammes in-situ")
    node_count = rows[selected[0]]["node_count"]
    snapshots = []
    for step in selected:
        row = rows[step]
        if row["node_count"] != node_count:
            raise ValueError(f"Nombre de nœuds incohérent au pas {step}")
        hist = row["histogram"]
        snapshots.append(histogram_snapshot(step, row["time_seconds"], node_count, widths,
                                            hist["counts"], hist["below"], hist["above"]))
    return histogram_report(edges, node_count, snapshots)


def plot_histograms(report, output, plt):
    edges = np.asarray(report["binning"]["edges"])
    threshold = report["display"]["x_linthresh"]
    fig, ax = plt.subplots(figsize=(11, 6))
    try:
        any_visible = False
        for snapshot in report["snapshots"]:
            density = np.asarray(snapshot["density"])
            # Empty classes stay zero in the JSON; gaps avoid log(0) in the plot.
            visible = np.where(density > 0, density, np.nan)
            any_visible |= bool(np.any(density > 0))
            label = f"t = {snapshot['time_seconds']:.6g} s (indice {snapshot['timestep_index']})"
            outside = snapshot["below"] + snapshot["above"]
            if outside:
                label += f" — hors plage : {outside / report['node_count']:.3%}"
            ax.stairs(visible, edges, baseline=None, linewidth=1.6, label=label)
        ax.set_xscale("symlog", linthresh=threshold)
        ax.set_yscale("log", nonpositive="mask")
        if not any_visible:
            ax.set_ylim(0.1, 1)
            ax.text(0.5, 0.5, "Toutes les pressions sont hors plage",
                    transform=ax.transAxes, ha="center")
        ax.set_xlim(float(edges[0]), float(edges[-1]))
        ax.set(xlabel="Pression (unités du modèle ; échelle symlog)",
               ylabel="Densité de probabilité (échelle logarithmique)",
               title=f"Distribution de pression aux nœuds — {report['node_count']:,} nœuds\n"
                     f"Classes communes : {report['binning']['method']}, "
                     f"K = {report['binning']['bin_count']}")
        ax.grid(alpha=0.2, which="both")
        ax.legend()
        fig.text(0.5, 0.02,
                 f"Axe x linéaire entre ±{threshold:.4g}, logarithmique au-delà. "
                 "Classes vides non tracées.\n"
                 "Probabilité d'une classe = densité × largeur en pression ; "
                 "elle ne se lit pas comme une aire sur ces axes transformés.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.10, 1, 1))
        fig.savefig(output, dpi=200)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dossier de snapshots ou fichier statistics_in-situ.json")
    parser.add_argument("--in-situ", action="store_true", help="Lire les effectifs calculés par le solveur")
    parser.add_argument("--steps", nargs="+", type=int,
                        help="Indices de snapshots distincts et croissants")
    parser.add_argument("--dt", type=float, help="Pas de temps ad-hoc en secondes")
    binning = parser.add_mutually_exclusive_group()
    binning.add_argument("--bins", type=parse_bins, help="rice (défaut) ou nombre entier positif de classes")
    binning.add_argument("--histogram-edges", type=Path, help="Lire les bornes (une par ligne)")
    parser.add_argument("--export-edges", type=Path, help="Écrire les bornes (une par ligne) dans un nouveau fichier")
    parser.add_argument("--output", type=Path, default=Path("figures/pressure_histogram.png"))
    args = parser.parse_args()
    if args.steps is not None and (args.steps != sorted(set(args.steps)) or args.steps[0] < 0):
        parser.error("--steps attend des indices distincts, croissants et positifs ou nuls")
    if args.in_situ:
        if any(value is not None for value in (args.dt, args.bins, args.histogram_edges, args.export_edges)):
            parser.error("En in-situ, les temps et les bornes sont lus dans le JSON du solveur")
    elif args.steps is None or args.dt is None:
        parser.error("L'analyse ad-hoc demande --steps et --dt")
    if args.output.suffix.lower() not in (".png", ".svg", ".pdf"):
        parser.error("--output doit finir par .png, .svg ou .pdf")
    json_path = args.output.with_suffix(".json")
    if json_path.name == "metrics.json":
        parser.error("Choisir un autre nom de sortie pour conserver metrics.json")
    outputs = {args.output.resolve(), json_path.resolve()}
    input_file = args.source if args.in_situ else args.histogram_edges
    if input_file is not None and input_file.resolve() in outputs:
        parser.error("Choisir une sortie différente du fichier d'entrée")
    if args.export_edges is not None and (args.export_edges.resolve() in outputs or args.export_edges.exists()):
        parser.error("--export-edges attend un nouveau fichier distinct de la figure et du JSON")

    try:
        # Check plotting dependencies before reading large fields.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if args.in_situ:
            report = read_in_situ_histograms(args.source, args.steps)
        else:
            edges = read_edges(args.histogram_edges) if args.histogram_edges is not None else None
            report = analyze_histograms(args.source, args.steps, args.dt, args.bins or "rice", edges=edges)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plot_histograms(report, args.output, plt)
        json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.export_edges is not None:
            write_edges(args.export_edges, report["binning"]["edges"])
        print(f"Classes communes : {report['binning']['method']}, K = {report['binning']['bin_count']}")
        for snapshot in report["snapshots"]:
            print(f"Indice {snapshot['timestep_index']}, t = {snapshot['time_seconds']:.6g} s : "
                  f"{sum(snapshot['counts'])}/{report['node_count']} nœuds dans la plage ; "
                  f"en dessous = {snapshot['below']}, au-dessus = {snapshot['above']} ; "
                  f"intégrale = {snapshot['density_integral']:.17g}")
        print(f"Figure : {args.output}")
        print(f"Données : {json_path}")
    except (ImportError, OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
