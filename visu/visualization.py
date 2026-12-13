import os
import time
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import pyvista as pv


def visualize2D_snapshots(snapshot_file):
    t0 = time.perf_counter()
    snap_dir = os.path.dirname(os.path.abspath(snapshot_file))
    num_nodes = json.load(open(os.path.join(snap_dir, "snapshots_meta.json")))["nodes_shape"][0]
    nodes_file = os.path.join(snap_dir, "nodes.bin")

    nodes = np.fromfile(nodes_file, dtype=np.float32).reshape((num_nodes, 3))
    pressure_1d = np.fromfile(snapshot_file, dtype=np.float32)
    t_read = time.perf_counter() - t0

    z_coords = nodes[:, 2]
    mid_z = 1000
    mid_z = z_coords[np.argmin(np.abs(z_coords - mid_z))]
    slice_mask = np.abs(z_coords - mid_z) < 1e-3

    X = nodes[slice_mask, 0]
    Y = nodes[slice_mask, 1]
    P = pressure_1d[slice_mask]

    fig, ax = plt.subplots(figsize=(8, 6))
    pressure_map = ax.tricontourf(X, Y, P, levels=30, cmap="viridis")
    fig.colorbar(pressure_map, ax=ax, label="Pressure (Pa)")
    ax.set_title(f"2D Pressure Field Map (XY Plane at Z ≈ {mid_z:.2f})")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    out = snapshot_file.replace(".bin", "_2d.png")
    fig.savefig(out, dpi=150)
    print("Figure :", out)
    json.dump({"script": "visu_2d", "file": snapshot_file, "t_read_s": t_read,
               "t_analysis_plot_s": time.perf_counter() - t0 - t_read,
               "bytes_read": os.path.getsize(nodes_file) + os.path.getsize(snapshot_file)},
              open(out.replace(".png", "_timing.json"), "w"), indent=1)


def visualize3D_snapshots(snapshot_file):
    t0 = time.perf_counter()
    snap_dir = os.path.dirname(os.path.abspath(snapshot_file))
    num_nodes = json.load(open(os.path.join(snap_dir, "snapshots_meta.json")))["nodes_shape"][0]
    nodes_file = os.path.join(snap_dir, "nodes.bin")

    nodes = np.fromfile(nodes_file, dtype=np.float32).reshape((num_nodes, 3))
    P = np.fromfile(snapshot_file, dtype=np.float32)
    t_read = time.perf_counter() - t0

    point_cloud = pv.PolyData(nodes)
    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(point_cloud, scalars=P, cmap="viridis", point_size=4)
    out = snapshot_file.replace(".bin", "_3d.png")
    plotter.screenshot(out)
    print("Figure :", out)
    json.dump({"script": "visu_3d", "file": snapshot_file, "t_read_s": t_read,
               "t_analysis_plot_s": time.perf_counter() - t0 - t_read,
               "bytes_read": os.path.getsize(nodes_file) + os.path.getsize(snapshot_file)},
              open(out.replace(".png", "_timing.json"), "w"), indent=1)


def visualize_sismo(sismo_file):
    t0 = time.perf_counter()
    meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sismo_file)), "sismos_meta.json")))
    data = np.fromfile(sismo_file, dtype=np.float32).reshape(meta["shape"])
    t_read = time.perf_counter() - t0
    X = np.arange(data.shape[1]) * meta["dt"]

    plt.figure()
    for r in range(data.shape[0]):
        plt.plot(X, data[r], label=f"receiver {r} {meta['receivers'][r]}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Sismic Signals")
    plt.legend()
    out = sismo_file.replace(".bin", ".png")
    plt.savefig(out, dpi=150)
    print("Figure :", out)
    json.dump({"script": "visu_sismo", "file": sismo_file, "t_read_s": t_read,
               "t_analysis_plot_s": time.perf_counter() - t0 - t_read,
               "bytes_read": os.path.getsize(sismo_file)},
              open(out.replace(".png", "_timing.json"), "w"), indent=1)


if __name__ == "__main__":
    if (len(sys.argv) != 2 and len(sys.argv) != 3):
        print("Missing argument(s) !")
        sys.exit(1)
    elif (not sys.argv[1].endswith(".bin")):
        print("The argument must be a .bin file !")
        sys.exit(1)
    elif ("snapshot" in os.path.basename(sys.argv[1])):
        if (len(sys.argv) == 3 and sys.argv[2] in ("2d", "2D")):
            visualize2D_snapshots(sys.argv[1])
        elif (len(sys.argv) == 3 and sys.argv[2] in ("3d", "3D")):
            visualize3D_snapshots(sys.argv[1])
        else:
            print("The second argument must be either '2d' or '3d' !")
            sys.exit(1)
    elif ("sismo" in os.path.basename(sys.argv[1])):
        visualize_sismo(sys.argv[1])
    else:
        print("The argument must be either a snapshot or a sismo file !")
        sys.exit(1)