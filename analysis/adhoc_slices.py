#!/usr/bin/env python3

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io 

AXES = {"x": 0, "y": 1, "z": 2}


def list_slices(folder):
    out = []
    for p in glob.glob(os.path.join(folder, "slice_*.bin")):
        m = re.search(r"slice_(\d+)\.bin$", p)
        if m:
            out.append((int(m.group(1)), p))
    if not out:
        raise SystemExit(f"Aucun slice_*.bin dans {folder}")
    return sorted(out)


def pick_frames(n, k):
    if k <= 0 or n == 0:
        return []
    return sorted(set(np.linspace(0, n - 1, min(k, n)).round().astype(int).tolist()))


def to_grid(plane, values):
    g = np.full((len(plane.uv), len(plane.uh)), np.nan, dtype=np.float32)
    g[plane.iv, plane.ih] = values
    return g


def plot_frames(plt, probe, plane, stack, iters, frames, out, tag):
    vmax = float(np.abs(stack).max()) or 1.0
    with probe.timer("plot"):
        for fi in frames:
            fig, ax = plt.subplots(figsize=(5.6, 4.6))
            pm = ax.pcolormesh(plane.uh, plane.uv, to_grid(plane, stack[fi]), shading="nearest",
                               cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            fig.colorbar(pm, ax=ax, label="pression")
            ax.set_aspect("equal")
            ax.set_title(f"{plane.label()}, it. {iters[fi]} ({tag})")
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"fig_slice_{tag}_{iters[fi]:05d}.png"), dpi=110)
            plt.close(fig)


def run_full(args, plt, axis, coord):
    probe = io.Probe("slices_full")
    meta = io.read_json(os.path.join(args.snap_dir, "snapshots_meta.json"))
    n_nodes = meta["snapshot_shape"][0] if meta else None
    xyz = io.read_nodes(args.snap_dir, probe)
    if coord < 0:
        coord = 0.5 * float(meta.get(f"l{'xyz'[axis]}", xyz[:, axis].max()))
    with probe.timer("compute"):
        plane = io.Plane(xyz, axis, coord)
    snaps = io.list_snapshots(args.snap_dir)
    iters, rows = [], []
    for it, path in snaps:
        p = io.read_snapshot(path, probe, n_nodes)
        with probe.timer("compute"):
            rows.append(p[plane.idx])
        iters.append(it)
    with probe.timer("compute"):
        stack = np.stack(rows)
        series = np.abs(stack).max(axis=1)
    plot_frames(plt, probe, plane, stack, iters, pick_frames(len(iters), args.frames), args.out, "full")
    return probe.save(args.out), plane, np.array(iters), stack, series


def run_slice(args, plt):
    probe = io.Probe("slices_slice")
    meta = io.read_json(os.path.join(args.slice_dir, "slice_meta.json"))
    if not meta:
        raise SystemExit(f"{args.slice_dir}/slice_meta.json introuvable")
    axis = AXES[meta["axis"]]
    with probe.timer("read"):
        coords = np.fromfile(os.path.join(args.slice_dir, meta["coords_file"]), dtype=np.float32).reshape(-1, 3)
        idx = np.fromfile(os.path.join(args.slice_dir, meta["indices_file"]), dtype=np.int32)
    probe.bytes_read += coords.nbytes + idx.nbytes
    probe.files_read += 2
    with probe.timer("compute"):
        plane = io.Plane(coords, axis, meta["coord_actual"])
    slices = list_slices(args.slice_dir)
    iters, rows = [], []
    for it, path in slices:
        with probe.timer("read"):
            v = np.fromfile(path, dtype=np.float32)
        probe.bytes_read += v.nbytes
        probe.files_read += 1
        if v.size != len(idx):
            raise SystemExit(f"{path} : {v.size} valeurs, {len(idx)} attendues")
        rows.append(v)
        iters.append(it)
    with probe.timer("compute"):
        stack = np.stack(rows)
        series = np.abs(stack).max(axis=1)
    plot_frames(plt, probe, plane, stack, iters, pick_frames(len(iters), args.frames), args.out, "slice")
    return probe.save(args.out), idx, np.array(iters), stack, series, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", help="snapshots complets (chemin « full »)")
    ap.add_argument("--slice-dir", help="slices écrites par le programme (chemin « slice »)")
    ap.add_argument("--out", default="analyse_adhoc")
    ap.add_argument("--axis", default="z", choices=list(AXES), help="normale du plan (sans --slice-dir)")
    ap.add_argument("--coord", type=float, default=-1.0, help="position du plan, m (défaut : milieu du domaine)")
    ap.add_argument("--frames", type=int, default=3, help="nombre d'images tracées par chemin")
    args = ap.parse_args()
    if not args.snap_dir and not args.slice_dir:
        ap.error("donner --snap-dir et/ou --slice-dir")
    os.makedirs(args.out, exist_ok=True)
    plt = io.setup_plot()

    summary = {"frames": args.frames}
    full = slc = None
    if args.slice_dir:
        meta = io.read_json(os.path.join(args.slice_dir, "slice_meta.json"))
        axis, coord = AXES[meta["axis"]], float(meta["coord_actual"])
    else:
        axis, coord = AXES[args.axis], args.coord

    if args.snap_dir:
        t, plane, it_f, st_f, se_f = run_full(args, plt, axis, coord)
        full = (it_f, st_f, plane)
        summary["full"] = {**t, "n_snapshots": int(len(it_f)), "plane_nodes": int(len(plane.idx)),
                           "plane": plane.label()}
        print(f"[full ] {len(it_f)} snapshots : lecture {t['read_s']:.3f} s | extraction/calcul {t['compute_s']:.3f} s "
              f"| tracé {t['plot_s']:.3f} s | {t['bytes_read'] / 1e6:.1f} Mo lus")
    if args.slice_dir:
        t, idx, it_s, st_s, se_s, meta = run_slice(args, plt)
        slc = (it_s, st_s, idx)
        summary["slice"] = {**t, "n_slices": int(len(it_s)), "plane_nodes": int(len(idx)),
                            "coord_actual": meta["coord_actual"], "axis": meta["axis"]}
        print(f"[slice] {len(it_s)} slices    : lecture {t['read_s']:.3f} s | calcul {t['compute_s']:.3f} s "
              f"| tracé {t['plot_s']:.3f} s | {t['bytes_read'] / 1e6:.1f} Mo lus")

    if full and slc:
        summary["indices_match"] = bool(np.array_equal(full[2].idx, slc[2]))
        common = sorted(set(full[0].tolist()) & set(slc[0].tolist()))
        if common and summary["indices_match"]:
            f_map = {it: k for k, it in enumerate(full[0].tolist())}
            s_map = {it: k for k, it in enumerate(slc[0].tolist())}
            d = max(float(np.abs(full[1][f_map[it]] - slc[1][s_map[it]]).max()) for it in common)
        else:
            d = float("nan")
        summary["max_abs_diff"] = d
        summary["n_common_iterations"] = len(common)
        print(f"vérification : mêmes nœuds = {summary['indices_match']}, écart max sur {len(common)} sorties communes = {d:g}")
        if summary["full"]["read_s"] > 0 and summary["slice"]["read_s"] > 0:
            summary["read_speedup"] = summary["full"]["read_s"] / summary["slice"]["read_s"]
    with open(os.path.join(args.out, "slices_adhoc.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
