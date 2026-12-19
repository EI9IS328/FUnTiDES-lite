#!/usr/bin/env python3
"""Plot SEM proxy sismograms, snapshot sections, binary slices and peak pressure maps."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analyze import load_metrics
from scripts.snapshot_io import load_mesh, load_snapshot


def save_metrics(section, values):
    # Simulation et visualisations partagent le rapport du dossier courant.
    path = Path("metrics.json")
    metrics = load_metrics()
    metrics["ad_hoc"]["visualization"][section] = values
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def plot_sismos(bin_path, output):
    start_read = perf_counter()
    # Native format: int32 receiver/sample counts, then float32 time + pressures.
    with bin_path.open("rb") as source:
        dimensions = np.fromfile(source, dtype="=i4", count=2)
        if dimensions.size != 2 or np.any(dimensions <= 0):
            raise ValueError("Expected positive receiver and sample counts")
        receivers, samples = map(int, dimensions)
        if bin_path.stat().st_size != 8 + 4 * samples * (receivers + 1):
            raise ValueError("Sismogram file size does not match its dimensions")
        values = np.fromfile(source, dtype="=f4")
    read_seconds = perf_counter() - start_read

    start_analysis = perf_counter()
    values = values.reshape(samples, receivers + 1)
    times = values[:, 0]
    pressures = values[:, 1:]
    preparation_seconds = perf_counter() - start_analysis

    start_visualization = perf_counter()
    fig, ax = plt.subplots()
    for receiver in range(receivers):
        ax.plot(times, pressures[:, receiver], label=f"receiver_{receiver}")
    ax.set(xlabel="Temps (s)", ylabel="Pression", title="Sismogrammes")
    ax.grid(True)
    ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    render_seconds = perf_counter() - start_visualization
    save_metrics("sismograms", {
        "read_seconds": read_seconds,
        "preparation_seconds": preparation_seconds,
        "render_seconds": render_seconds,
    })
    print(output)


def edges(centers):
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0], midpoints, centers[-1]]


def plane_grid(coordinates, binary_slice, requested_z):
    """Map the fixed mesh to rows and columns once for the whole time series."""
    if binary_slice:
        fixed = np.flatnonzero(np.ptp(coordinates, axis=0) == 0)
        if len(fixed) != 1:
            raise ValueError("Expected one XY, XZ or YZ plane in slice_mesh.bin")
        normal = fixed[0]
        position = coordinates[0, normal]
        selected = slice(None)
    else:
        normal = 2
        levels = np.unique(coordinates[:, normal])
        target = (levels[0] + levels[-1]) / 2 if requested_z is None else requested_z
        position = levels[np.argmin(abs(levels - target))]
        selected = np.flatnonzero(coordinates[:, normal] == position)

    a, b = [axis for axis in range(3) if axis != normal]
    u, columns = np.unique(coordinates[selected, a], return_inverse=True)
    v, rows = np.unique(coordinates[selected, b], return_inverse=True)
    cells = rows * len(u) + columns
    if (len(u) < 2 or len(v) < 2 or len(cells) != len(u) * len(v)
            or len(np.unique(cells)) != len(cells)):
        raise ValueError("Expected a complete Cartesian plane without duplicate nodes")
    return selected, rows, columns, u, v, "xyz"[a], "xyz"[b], "xyz"[normal], position


def plot_snapshots(paths, requested_z, out_dir, *, binary_slice=False):
    start_read = perf_counter()
    mesh_name = "slice_mesh.bin" if binary_slice else "mesh.bin"
    coordinates = load_mesh(paths[0].parent / mesh_name)
    node_count = len(coordinates)
    read_seconds = perf_counter() - start_read
    start_analysis = perf_counter()
    selected, rows, columns, u, v, xlabel, ylabel, normal, position = plane_grid(
        coordinates, binary_slice, requested_z)
    del coordinates
    planes = []
    scale = 0.0
    preparation_seconds = perf_counter() - start_analysis
    for path in paths:
        start_read = perf_counter()
        data = load_snapshot(path, node_count)
        read_seconds += perf_counter() - start_read
        start_analysis = perf_counter()
        pressure = np.empty((len(v), len(u)), dtype=data.dtype)
        pressure[rows, columns] = data[selected]
        del data
        planes.append((path, pressure))
        scale = max(scale, np.max(np.abs(pressure)))
        preparation_seconds += perf_counter() - start_analysis

    # One symmetric scale keeps amplitudes comparable across time.
    if scale == 0:
        scale = 1
    out_dir.mkdir(parents=True, exist_ok=True)
    render_seconds = 0.0
    for path, pressure in planes:
        start_visualization = perf_counter()
        fig, ax = plt.subplots()
        image = ax.pcolormesh(edges(u), edges(v), pressure,
                              cmap="RdBu_r", vmin=-scale, vmax=scale)
        step = int(path.stem.split("_")[-1])
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f"Pression au pas {step} — {normal} = {position:g}")
        ax.set_aspect("equal")
        fig.colorbar(image, ax=ax, label="Pression")
        output = out_dir / f"{path.stem}.pdf"
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)
        render_seconds += perf_counter() - start_visualization
        print(output)
    save_metrics("slices" if binary_slice else "snapshots", {
        "read_seconds": read_seconds,
        "preparation_seconds": preparation_seconds,
        "render_seconds": render_seconds,
    })


def compare_peak(directory, interval):
    """Compare the full 3D peak with raw snapshots from the same run."""
    report_path = directory / "metrics.json"
    if not report_path.is_file():
        report_path = directory.parent / "metrics.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    sim = report["simulation"]
    count, cadence, nodes = sim["sample_count"], sim["snapshot_interval"], sim["node_count"]
    if not all(type(n) is int and n > 0 for n in (count, cadence, nodes)):
        raise ValueError(f"Paramètres de simulation invalides dans {report_path}")
    if not report.get("peak_pressure") or not sim["snapshot_count"]:
        raise ValueError("Utiliser --peak-pressure et --is-snapshots dans la même simulation")
    if interval is None:
        interval = cadence
    if interval <= 0 or interval % cadence:
        raise ValueError(f"--interval doit être un multiple positif du pas de sortie ({cadence})")

    # Use the simulation length to catch a missing final snapshot as well.
    expected = range(0, count, cadence)
    if sim["snapshot_count"] != len(expected):
        raise ValueError(f"Nombre de snapshots incohérent dans {report_path}")
    files = {path.name for path in directory.glob("snapshot_*.bin") if path.is_file()}
    for step in expected:
        name = f"snapshot_{step}.bin"
        if name not in files:
            raise ValueError(f"Snapshot manquant dans {directory} : {name}")
    if len(files) != len(expected):
        raise ValueError(f"Snapshots supplémentaires dans {directory}, vérifier le dossier de simulation")

    peak = load_snapshot(directory / "peak_pressure.bin", nodes)
    if np.any(peak < 0):
        raise ValueError("La carte des amplitudes maximales contient des valeurs négatives")
    sampled = np.zeros_like(peak)
    for step in range(0, count, interval):
        field = load_snapshot(directory / f"snapshot_{step}.bin", nodes)
        np.abs(field, out=field)
        np.maximum(sampled, field, out=sampled)
        del field

    # A subset of the time steps cannot produce a larger maximum at any node.
    if np.any(sampled > peak) or (interval == 1 and not np.array_equal(sampled, peak)):
        raise ValueError("Cartes incompatibles, vérifier que les fichiers proviennent de la même simulation")
    difference = np.subtract(peak, sampled, dtype=np.float64)
    amplitude = float(peak.max())
    stats = {
        "maximum_absolute_error": float(difference.max()),
        "normalized_rmse": float(np.sqrt(np.mean(np.square(difference))) / amplitude) if amplitude else 0.0,
        "underestimated_percent": 100 * np.count_nonzero(difference) / nodes,
    }
    return peak, sampled, interval, stats


def plot_peak(directory, interval, requested_z, out_dir, *, filename=None):
    peak, sampled, interval, stats = compare_peak(directory, interval)
    coordinates = load_mesh(directory / "mesh.bin")
    if len(coordinates) != len(peak):
        raise ValueError("Nombre de nœuds incompatible entre mesh.bin et la carte de pression")
    selected, rows, columns, x, y, _, _, _, z = plane_grid(coordinates, False, requested_z)

    def section(field):
        values = np.empty((len(y), len(x)), dtype=field.dtype)
        values[rows, columns] = field[selected]
        return values

    reference, estimate = section(peak), section(sampled)
    missed = reference - estimate
    limit = float(reference.max()) or 1.0
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    for ax, values, title in zip(axes[:2], (reference, estimate),
                                  ("In situ · tous les pas", f"Ad hoc · k = {interval}")):
        image = ax.pcolormesh(edges(x), edges(y), values, cmap="magma",
                              vmin=0, vmax=limit, rasterized=True)
        ax.set_title(title)
    fig.colorbar(image, ax=axes[:2], label="Amplitude maximale", shrink=.8)
    axes[2].set_title("Amplitude manquée")
    if missed.max() > 0:
        error = axes[2].pcolormesh(edges(x), edges(y), missed, cmap="Blues", vmin=0,
                                   vmax=float(missed.max()), rasterized=True)
        fig.colorbar(error, ax=axes[2], label="In situ − ad hoc", shrink=.8)
    else:
        axes[2].set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        axes[2].text(.5, .5, "Écart nul sur cette coupe", ha="center", va="center",
                     transform=axes[2].transAxes)
    for ax in axes:
        ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")
    fig.suptitle(f"Maximum temporel de |p| · coupe à z = {z:g} m")
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / (filename or f"peak_pressure_k{interval}.pdf")
    fig.savefig(output)
    plt.close(fig)
    print(f"Erreur maximale 3D : {stats['maximum_absolute_error']:.6g}")
    print(f"RMSE normalisée 3D : {stats['normalized_rmse']:.6g}")
    print(f"Nœuds sous-estimés : {stats['underestimated_percent']:.6g} %")
    print(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sismos = commands.add_parser("sismos")
    sismos.add_argument("bin", type=Path)
    sismos.add_argument("--output", type=Path, default=Path("sismos.pdf"))
    snapshots = commands.add_parser("snapshots")
    snapshots.add_argument(
        "directory", type=Path, help="directory containing snapshot_<step>.bin files"
    )
    snapshots.add_argument("--z", type=float, help="nearest available z plane")
    snapshots.add_argument("--out-dir", type=Path, default=Path("figures"))
    slices = commands.add_parser("slices")
    slices.add_argument("directory", type=Path, help="directory containing slice_mesh.bin and slice_<step>.bin")
    slices.add_argument("--out-dir", type=Path, default=Path("figures"))
    for output_command in (snapshots, slices):
        output_command.add_argument("--steps", nargs="+", type=int,
                                    help="Render only the selected existing time step indices")
    peak = commands.add_parser("peak", help="compare peak pressure with sampled snapshots")
    peak.add_argument("directory", type=Path, help="mesh, peak_pressure.bin and raw snapshots from one run")
    peak.add_argument("--interval", type=int, help="sampling interval in steps (default: saved cadence)")
    peak.add_argument("--z", type=float, help="nearest available z plane")
    peak.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.command == "sismos":
        plot_sismos(args.bin, args.output)
    elif args.command == "peak":
        try:
            plot_peak(args.directory.resolve(), args.interval, args.z, args.out_dir)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(str(error))
    else:
        binary_slice = args.command == "slices"
        prefix = "slice_" if binary_slice else "snapshot_"
        if not args.directory.is_dir():
            parser.error(f"Directory does not exist: {args.directory}")
        if args.steps is None:
            paths = sorted(
                (path for path in args.directory.glob(f"{prefix}*.bin")
                 if path.is_file() and path.stem.removeprefix(prefix).isdigit()),
                key=lambda path: int(path.stem.removeprefix(prefix)),
            )
        else:
            if any(step < 0 for step in args.steps) or len(set(args.steps)) != len(args.steps):
                parser.error("--steps requires distinct nonnegative indices")
            paths = [args.directory / f"{prefix}{step}.bin" for step in sorted(args.steps)]
            for path in paths:
                if not path.is_file():
                    parser.error(f"Missing output for a requested step: {path}")
        if not paths:
            parser.error(f"No {prefix}<step>.bin files found in {args.directory}")
        try:
            plot_snapshots(paths, None if binary_slice else args.z, args.out_dir, binary_slice=binary_slice)
        except (OSError, ValueError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
