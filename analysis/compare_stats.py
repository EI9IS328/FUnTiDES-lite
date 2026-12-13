#!/usr/bin/env python3

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io 

FIELDS = {"max": "pnMaxs_field.bin", "min": "pnMins_field.bin",
          "mean": "pnMeans_field.bin", "median": "pnMedians_field.bin"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--stats-dir", default="stats", help="dossier --stats-folder du run (pn*_field.bin)")
    ap.add_argument("--out", default=None, help="dossier de sortie (défaut : --stats-dir)")
    ap.add_argument("--stats-interval", type=int, default=0, help="intervalle in-situ (information)")
    ap.add_argument("--max-median-gb", type=float, default=2.0,
                    help="la médiane exacte garde tous les snapshots en mémoire ; sautée au-delà de ce volume")
    args = ap.parse_args()
    out = args.out or args.stats_dir
    os.makedirs(out, exist_ok=True)

    ins = {}
    for k, fn in FIELDS.items():
        p = os.path.join(args.stats_dir, fn)
        if not os.path.exists(p):
            raise SystemExit(f"{p} introuvable (run avec --stats ?)")
        ins[k] = np.fromfile(p, dtype=np.float32).astype(np.float64)

    probe = io.Probe("compare_stats")
    snaps = io.list_snapshots(args.snap_dir)
    n = len(ins["max"])
    mx = mn = sm = None
    keep = []
    keep_all = len(snaps) * n * 4 <= args.max_median_gb * 1e9
    for it, path in snaps:
        p = io.read_snapshot(path, probe, n).astype(np.float64)
        mx = p.copy() if mx is None else np.maximum(mx, p)
        mn = p.copy() if mn is None else np.minimum(mn, p)
        sm = p.copy() if sm is None else sm + p
        if keep_all:
            keep.append(p.astype(np.float32))
    ref = {"max": mx, "min": mn, "mean": sm / len(snaps)}
    if keep_all:
        ref["median"] = np.median(np.stack(keep), axis=0).astype(np.float64)
        keep.clear()

    amp = float(max(np.abs(ins["max"]).max(), np.abs(ins["min"]).max(), 1e-300))
    res = {"n_snapshots": len(snaps), "n_nodes": n, "stats_interval": args.stats_interval,
           "amplitude_max": amp}
    print(f"{len(snaps)} snapshots, {n} nœuds, amplitude max {amp:.4g}")
    for k in FIELDS:
        if k not in ref:
            res[k] = None
            print(f"  {k:7s} sauté (trop volumineux pour la mémoire)")
            continue
        d = np.abs(ins[k] - ref[k])
        res[k] = {"abs_max": float(d.max()), "rel_amp_max": float(d.max() / amp),
                  "rel_amp_mean": float(d.mean() / amp),
                  "nodes_differing_fraction": float(np.mean(d > 1e-6 * amp))}
        print(f"  {k:7s} écart max {d.max():.3e}  (= {100 * d.max() / amp:.4f} % de l'amplitude) ; "
              f"nœuds différents : {100 * res[k]['nodes_differing_fraction']:.3f} %")
    with open(os.path.join(out, "compare_stats.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
