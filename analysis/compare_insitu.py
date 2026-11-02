#!/usr/bin/env python3
"""Compare les analyses in-situ (C++) à la référence ad-hoc (Python).

Critère d'évaluation du TP2 : « mêmes résultats que l'ad-hoc, ou écarts expliqués ».

Entrées
  --insitu-dir   dossier --insitu-folder du run (insitu_snapshot_stats.csv,
                 insitu_sismo_stats.csv, insitu_pod.json, insitu_pod_modes.bin)
  --adhoc-dir    dossier --out de adhoc_histograms.py / adhoc_ml.py
                 (snapshot_stats.csv, sismo_stats.csv, ml_results.json)
  --snap-dir     snapshots du MÊME run (pour recalculer la POD exacte : angles
                 entre sous-espaces in-situ / ad-hoc)

Sorties (dans --out) : insitu_vs_adhoc.json (chiffres bruts) + un résumé imprimé.

  1. Statistiques : pour chaque colonne, plus grand écart relatif
       |insitu - adhoc| / max(|adhoc|, échelle)   (échelle = plus grande valeur
     absolue de la colonne, pour ne pas diviser par ~0).
  2. POD : écart relatif des valeurs singulières, énergie cumulée, et angles
     principaux entre les k premiers modes in-situ et ad-hoc.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adhoc_io as io  # noqa: E402


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def compare_table(a, b, key=None):
    """a = in-situ, b = ad-hoc. Écarts relatifs par colonne commune."""
    cols = [c for c in a if c in b and c not in (key, "iteration", "receiver")]
    out = {}
    for c in cols:
        n = min(len(a[c]), len(b[c]))
        x, y = a[c][:n], b[c][:n]
        scale = max(np.abs(y).max(), 1e-300)
        out[c] = {"max_rel_err": float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-6 * scale))),
                  "max_err_vs_scale": float(np.max(np.abs(x - y)) / scale)}
    return out


def exact_pod(snap_dir, interval_iters):
    """POD exacte (matrice de Gram) des snapshots dont l'itération est un multiple
    de interval_iters, à la manière de adhoc_ml.py."""
    probe = io.Probe("compare")
    snaps = [(it, p) for it, p in io.list_snapshots(snap_dir) if it % interval_iters == 0]
    X = np.stack([io.read_snapshot(p, probe) for _, p in snaps]).astype(np.float64)
    G = X @ X.T
    w, U = np.linalg.eigh(G)
    o = np.argsort(w)[::-1]
    w, U = np.clip(w[o], 0, None), U[:, o]
    sigma = np.sqrt(w)
    keep = sigma > 1e-10 * sigma[0]
    modes = (X.T @ U[:, keep]) / sigma[keep]
    return sigma, modes, X


def principal_angles(A, B):
    """Angles (degrés) entre les sous-espaces engendrés par les colonnes de A et B."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    s = np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insitu-dir", required=True)
    ap.add_argument("--adhoc-dir", required=True)
    ap.add_argument("--snap-dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or args.insitu_dir
    os.makedirs(out, exist_ok=True)
    res = {}

    # 1. statistiques ---------------------------------------------------------
    for name, a_file, b_file in (("snapshots", "insitu_snapshot_stats.csv", "snapshot_stats.csv"),
                                 ("sismos", "insitu_sismo_stats.csv", "sismo_stats.csv")):
        pa, pb = os.path.join(args.insitu_dir, a_file), os.path.join(args.adhoc_dir, b_file)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        res[name] = compare_table(read_csv(pa), read_csv(pb))
        print(f"\nStatistiques {name} (écart relatif max, in-situ vs ad-hoc) :")
        for c, d in res[name].items():
            print(f"  {c:18s} {d['max_rel_err']:10.2e}   (vs échelle de la colonne : {d['max_err_vs_scale']:.2e})")

    # 2. POD ------------------------------------------------------------------
    pj = os.path.join(args.insitu_dir, "insitu_pod.json")
    if os.path.exists(pj):
        ins = json.load(open(pj))
        sig_in = np.array(ins["sigma"])
        r = len(sig_in)
        pod = {"rank": r, "max_rank": ins["max_rank"], "snapshots_fed": ins["snapshots_fed"],
               "truncated_energy_fraction": ins["truncated_energy"] / ins["total_energy"],
               "basis_bytes": ins["basis_bytes"]}
        if args.snap_dir:
            sigma, modes, X = exact_pod(args.snap_dir, ins["interval_iterations"])
            k = min(r, len(sigma))
            rel = np.abs(sig_in[:k] - sigma[:k]) / sigma[:k]
            pod["sigma_rel_err"] = rel.tolist()
            pod["sigma_rel_err_max_first5"] = float(rel[:5].max())
            e_ex = np.cumsum(sigma ** 2) / (sigma ** 2).sum()
            e_in = np.cumsum(sig_in ** 2) / ins["total_energy"]
            pod["energy_cum_in_situ"] = e_in.tolist()
            pod["energy_cum_exact"] = e_ex[:r].tolist()
            mf = os.path.join(args.insitu_dir, ins.get("modes_file") or "")
            if ins.get("modes_file") and os.path.exists(mf):
                M = np.fromfile(mf, dtype=np.float32).reshape(r, -1).astype(np.float64).T
                ang = {}
                for kk in sorted({1, 2, 3, 5, 10, r}):
                    if kk <= min(r, modes.shape[1]):
                        ang[kk] = float(principal_angles(M[:, :kk], modes[:, :kk]).max())
                pod["max_principal_angle_deg"] = ang
                pod["orthonormality_error"] = float(np.abs(M.T @ M - np.eye(r)).max())
        res["pod"] = pod
        print("\nPOD in-situ (incrémentale) vs exacte :")
        print(f"  rang {pod['rank']} (max {pod['max_rank']}), {pod['snapshots_fed']} snapshots, "
              f"énergie tronquée {100 * pod['truncated_energy_fraction']:.3g} %, base {pod['basis_bytes'] / 1e6:.1f} Mo")
        if "sigma_rel_err" in pod:
            print("  écart relatif des valeurs singulières :",
                  " ".join(f"{e:.1e}" for e in pod["sigma_rel_err"][:8]), "...")
            print(f"  énergie cumulée (in-situ / exacte) sur {pod['rank']} modes : "
                  f"{100 * pod['energy_cum_in_situ'][-1]:.3f} % / {100 * pod['energy_cum_exact'][-1]:.3f} %")
        if "max_principal_angle_deg" in pod:
            print("  angle principal max entre sous-espaces (deg) :",
                  {k: f"{v:.2e}" for k, v in pod["max_principal_angle_deg"].items()})
            print(f"  erreur d'orthonormalité de la base : {pod['orthonormality_error']:.1e}")

    with open(os.path.join(out, "insitu_vs_adhoc.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\n-> {os.path.join(out, 'insitu_vs_adhoc.json')}")


if __name__ == "__main__":
    main()
