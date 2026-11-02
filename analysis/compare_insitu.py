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
  3. Vitesse de propagation (snapshots et sismos) : insitu_velocity.json contre
     ml_results.json, écart exprimé en erreurs-types.
  4. SVD des sismos : valeurs singulières en flux (matrice de Gram) contre np.linalg.svd.
  5. Cartes par nœud et k-means sur les cartes : cartes in-situ contre cartes
     recalculées depuis les snapshots ; accord des étiquettes (indice de Rand ajusté,
     ARI = 1 : partitions identiques) et écart des centres.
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


def adjusted_rand(a, b):
    """Indice de Rand ajusté entre deux partitions (invariant aux permutations d'étiquettes)."""
    a = np.asarray(a).astype(np.int64)
    b = np.asarray(b).astype(np.int64)
    n = len(a)
    ka, kb = a.max() + 1, b.max() + 1
    cont = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(np.float64)
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_ij = comb2(cont).sum()
    sum_a, sum_b = comb2(cont.sum(1)).sum(), comb2(cont.sum(0)).sum()
    expected = sum_a * sum_b / comb2(n)
    mx = 0.5 * (sum_a + sum_b)
    return float((sum_ij - expected) / (mx - expected)) if mx != expected else 1.0


def best_match_fraction(a, b):
    """Part des nœuds ayant la même région après la meilleure correspondance des
    numéros (essai de toutes les permutations, k <= 8)."""
    import itertools
    a = np.asarray(a).astype(np.int64)
    b = np.asarray(b).astype(np.int64)
    ka, kb = a.max() + 1, b.max() + 1
    cont = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb)
    k = int(min(ka, kb))
    best = 0
    for perm in itertools.permutations(range(int(kb)), k):
        best = max(best, sum(cont[i, perm[i]] for i in range(k)))
    return float(best / len(a))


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
    ap.add_argument("--interval", type=int, default=0,
                    help="intervalle (itérations) des analyses in-situ (défaut : celui des snapshots)")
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

    ml_path = os.path.join(args.adhoc_dir, "ml_results.json")
    ml = json.load(open(ml_path)) if os.path.exists(ml_path) else {}

    # 3. vitesse ----------------------------------------------------------------
    vp = os.path.join(args.insitu_dir, "insitu_velocity.json")
    if os.path.exists(vp) and ml:
        iv = json.load(open(vp))
        res["velocity"] = {}
        print("\nVitesse de propagation (m/s) :")
        for key, mlkey in (("snapshots", "velocity_snapshots"), ("sismos", "velocity_sismos")):
            a, b = iv.get(key), ml.get(mlkey)
            if not a or not b:
                print(f"  {key}: non disponible (in-situ {bool(a)}, ad-hoc {bool(b)})")
                continue
            se = max(a["c_stderr"], b["c_stderr"], 1e-12)
            d = {"insitu": a["c_estimated"], "insitu_stderr": a["c_stderr"], "adhoc": b["c_estimated"],
                 "adhoc_stderr": b["c_stderr"], "diff": a["c_estimated"] - b["c_estimated"],
                 "diff_in_stderr": (a["c_estimated"] - b["c_estimated"]) / se}
            res["velocity"][key] = d
            print(f"  {key:10s} in-situ {a['c_estimated']:8.2f} ± {a['c_stderr']:.2f} | ad-hoc {b['c_estimated']:8.2f} "
                  f"± {b['c_stderr']:.2f} | écart {d['diff']:+.3f} ({d['diff_in_stderr']:+.2f} erreur-type)")

    # 4. SVD des sismos --------------------------------------------------------------
    sp = os.path.join(args.insitu_dir, "insitu_sismo_svd.json")
    if os.path.exists(sp) and ml.get("velocity_sismos", {}).get("svd_singular_values"):
        si = np.array(json.load(open(sp))["singular_values"])
        sa = np.array(ml["velocity_sismos"]["svd_singular_values"])
        n = min(len(si), len(sa))
        rel = np.abs(si[:n] - sa[:n]) / sa[:n]
        res["sismo_svd"] = {"rel_err": rel.tolist(), "k99_insitu": json.load(open(sp))["svd_k99"],
                            "k99_adhoc": ml["velocity_sismos"]["svd_k99"]}
        print("\nSVD des sismos (Gram en flux contre np.linalg.svd) :")
        print("  écart relatif des valeurs singulières :", " ".join(f"{e:.1e}" for e in rel[:8]), "...")
        print(f"  modes pour 99 % de l'énergie : in-situ {res['sismo_svd']['k99_insitu']} / ad-hoc {res['sismo_svd']['k99_adhoc']}")

    # 5. cartes et k-means ----------------------------------------------------------
    mp_file = os.path.join(args.insitu_dir, "insitu_map_maxabs.bin")
    if os.path.exists(mp_file) and args.snap_dir:
        import adhoc_ml
        interval = args.interval or int(io.read_json(os.path.join(args.snap_dir, "snapshots_meta.json")).get("snap_interval", 1))
        snaps = [(it, p_) for it, p_ in io.list_snapshots(args.snap_dir) if it % interval == 0]
        probe = io.Probe("compare")
        X = np.stack([io.read_snapshot(p_, probe) for _, p_ in snaps])
        iters = np.array([it for it, _ in snaps])
        dt = io.snapshot_dt(args.snap_dir, 0.0)
        arrival_rel = ml.get("arrival_rel", 1e-3)
        mx, tf, tp, mrun = adhoc_ml.node_maps(X, iters, arrival_rel)
        d = args.insitu_dir
        ix = np.fromfile(os.path.join(d, "insitu_map_maxabs.bin"), dtype=np.float32)
        itf = np.fromfile(os.path.join(d, "insitu_map_tfirst.bin"), dtype=np.int32)
        itp = np.fromfile(os.path.join(d, "insitu_map_tpeak.bin"), dtype=np.int32)
        nz = mx > 0
        maps = {"maxabs_max_rel_err": float(np.max(np.abs(ix[nz] - mx[nz]) / mx[nz])) if nz.any() else 0.0,
                "tfirst_identical_fraction": float(np.mean(itf == tf)),
                "tpeak_identical_fraction": float(np.mean(itp == tp)), "interval": interval,
                "n_snapshots": int(len(iters))}
        res["maps"] = maps
        print(f"\nCartes par nœud (in-situ contre recalcul depuis {len(iters)} snapshots, intervalle {interval}) :")
        print(f"  max |p| : écart relatif max {maps['maxabs_max_rel_err']:.1e} ; première arrivée identique pour "
              f"{100 * maps['tfirst_identical_fraction']:.4f} % des nœuds ; instant du pic identique pour "
              f"{100 * maps['tpeak_identical_fraction']:.4f} %")
        kj = os.path.join(d, "insitu_kmeans.json")
        kl = os.path.join(d, "insitu_kmeans_labels.bin")
        al = os.path.join(args.adhoc_dir, "kmeans_maps_labels.bin")
        if os.path.exists(kj) and os.path.exists(kl) and os.path.exists(al):
            ik = json.load(open(kj))
            lab_i = np.fromfile(kl, dtype=np.int8)
            lab_a = np.fromfile(al, dtype=np.int8)
            ak = ml["kmeans_maps"]
            ci, ca = np.array(ik["centroids"]), np.array(ak["centroids"])
            km = {"k_insitu": ik["k"], "k_adhoc": ak["k"], "ari": adjusted_rand(lab_i, lab_a),
                  "matched_fraction": best_match_fraction(lab_i, lab_a),
                  "centroid_max_dist_to_nearest": float(max(np.linalg.norm(ca - c_, axis=1).min() for c_ in ci)),
                  "inertia_insitu": ik["inertia"], "inertia_adhoc": ak["inertia"],
                  "sizes_insitu": ik["sizes"], "sizes_adhoc": ak["sizes"]}
            res["kmeans_maps"] = km
            print(f"  k-means (k = {ik['k']}) : ARI = {km['ari']:.4f}, même région (meilleure "
                  f"correspondance) pour {100 * km['matched_fraction']:.2f} % des nœuds, distance max d'un centre in-situ au centre ad-hoc le plus proche {km['centroid_max_dist_to_nearest']:.2e}")
            print(f"    inertie in-situ {ik['inertia']:.5g} / ad-hoc {ak['inertia']:.5g} ; "
                  f"tailles in-situ {ik['sizes']} / ad-hoc {ak['sizes']}")

    with open(os.path.join(out, "insitu_vs_adhoc.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"\n-> {os.path.join(out, 'insitu_vs_adhoc.json')}")


if __name__ == "__main__":
    main()
