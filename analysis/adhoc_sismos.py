#!/usr/bin/env python3

import argparse
import json
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io 
import adhoc_histograms as hist 
import adhoc_ml  


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sismo-dir", required=True)
    ap.add_argument("--out", default="analyse_adhoc")
    ap.add_argument("--src", type=float, nargs=3, default=[1010.0, 1010.0, 1010.0], metavar=("X", "Y", "Z"))
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--c-model", type=float, default=1500.0, help="vitesse du modèle, pour comparaison (m/s)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    original, cache = io.load_sismos, {}

    def cached(folder, probe):
        if folder not in cache:
            cache[folder] = original(folder, probe)
        return cache[folder]

    io.load_sismos = cached

    probe = io.Probe("sismos")
    plt = io.setup_plot()
    ns = types.SimpleNamespace(sismo_dir=args.sismo_dir, src=args.src, bins=args.bins)
    hist.analyse_sismos(ns, probe, args.out, plt)        

    data, dt, coords = io.load_sismos(args.sismo_dir, probe)
    with probe.timer("compute"):
        try:
            vs, dist, t_pick, fit = adhoc_ml.velocity_from_sismos(data, dt, coords, args.src)
        except ZeroDivisionError:         
            vs = {"c_estimated": float("nan"), "c_stderr": float("nan")}
        sv = np.linalg.svd(data.astype(np.float64), compute_uv=False)
        en = np.cumsum(sv ** 2) / max((sv ** 2).sum(), 1e-300)
    vs["svd_k99"] = int(np.searchsorted(en, 0.99) + 1)
    vs["svd_singular_values"] = sv.tolist()
    with open(os.path.join(args.out, "ml_results.json"), "w") as f:
        json.dump({"velocity_sismos": vs, "c_model": args.c_model}, f, indent=1, default=float)

    t = probe.save(args.out)
    print(f"vitesse (sismos) : {vs['c_estimated']:.0f} ± {vs['c_stderr']:.0f} m/s ; "
          f"SVD : 99 % en {vs['svd_k99']} modes sur {len(sv)}")
    print(f"lecture {t['read_s']:.3f} s | calcul {t['compute_s']:.3f} s | tracé {t['plot_s']:.3f} s "
          f"| {t['bytes_read'] / 1e6:.1f} Mo lus")


if __name__ == "__main__":
    main()
