#!/usr/bin/env python3
"""Plot SEM proxy sismograms, horizontal sections of snapshots and binary slices."""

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
        output = out_dir / f"{path.stem}.svg"
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)
        render_seconds += perf_counter() - start_visualization
        print(output)
    save_metrics("slices" if binary_slice else "snapshots", {
        "read_seconds": read_seconds,
        "preparation_seconds": preparation_seconds,
        "render_seconds": render_seconds,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sismos = commands.add_parser("sismos")
    sismos.add_argument("bin", type=Path)
    sismos.add_argument("--output", type=Path, default=Path("sismos.svg"))
    snapshots = commands.add_parser("snapshots")
    snapshots.add_argument(
        "directory", type=Path, help="directory containing snapshot_<step>.bin files"
    )
    snapshots.add_argument("--z", type=float, help="nearest available z plane")
    snapshots.add_argument("--out-dir", type=Path, default=Path("figures"))
    slices = commands.add_parser("slices")
    slices.add_argument("directory", type=Path, help="directory containing slice_mesh.bin and slice_<step>.bin")
    slices.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.command == "sismos":
        plot_sismos(args.bin, args.output)
    else:
        binary_slice = args.command == "slices"
        prefix = "slice_" if binary_slice else "snapshot_"
        if not args.directory.is_dir():
            parser.error(f"Directory does not exist: {args.directory}")
        paths = sorted(
            (path for path in args.directory.glob(f"{prefix}*.bin")
             if path.is_file() and path.stem.removeprefix(prefix).isdigit()),
            key=lambda path: int(path.stem.removeprefix(prefix)),
        )
        if not paths:
            parser.error(f"No {prefix}<step>.bin files found in {args.directory}")
        try:
            plot_snapshots(paths, None if binary_slice else args.z, args.out_dir, binary_slice=binary_slice)
        except (OSError, ValueError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
