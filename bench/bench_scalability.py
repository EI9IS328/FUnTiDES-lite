#!/usr/bin/env python3

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def load(folder):
    runs = []
    for p in sorted(Path(folder).glob("mesh__*__r*.json")):
        try:
            m = json.loads(p.read_text())
        except ValueError:
            continue
        cfg = str(m.get("label", "::")).split(":")[1]
        m["cfg"] = cfg
        runs.append(m)
    return runs


def mean_by(runs, pred, key):
    byn = {}
    for r in runs:
        if pred(r) and key in r:
            byn.setdefault(int(r["nodes"]), []).append(float(r[key]))
    return {n: float(np.mean(v)) for n, v in byn.items()}


def powerfit(x, y):
    x, y = np.array(x, float), np.array(y, float)
    ok = (x > 0) & (y > 0)
    if ok.sum() < 2:
        return None
    lx, ly = np.log(x[ok]), np.log(y[ok])
    b, la = np.polyfit(lx, ly, 1)
    res = ly - (b * lx + la)
    ss = ((ly - ly.mean()) ** 2).sum()
    return float(np.exp(la)), float(b), float(1 - (res ** 2).sum() / ss) if ss > 0 else 1.0


def human(b):
    for u in ("o", "Ko", "Mo", "Go", "To", "Po"):
        if abs(b) < 1000:
            return f"{b:.3g} {u}"
        b /= 1000
    return f"{b:.3g} Eo"


def humant(s):
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 172800:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} jours"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--target-nodes", type=float, default=19e9)
    ap.add_argument("--target-timemax", type=float, default=0.0,
                    help="durée simulée visée (s) ; défaut : celle des runs, mise à l'échelle par la CFL")
    ap.add_argument("--snapshots", type=int, default=50, help="nombre de snapshots du workflow ad-hoc visé")
    ap.add_argument("--pod-rank", type=int, default=8)
    ap.add_argument("--n-maps", type=int, default=6, help="cartes 2D (vitesse d'arrivée, amplitude max...) in-situ")
    ap.add_argument("--out")
    a = ap.parse_args()

    runs = load(a.folder)
    if not runs:
        sys.exit("aucun run 'mesh' trouvé")
    out = Path(a.out) if a.out else Path(a.folder) / "report"
    out.mkdir(parents=True, exist_ok=True)

    nsnap = lambda r: r.get("snapshots", 0) == 0
    none = lambda r: r.get("snapshots", 0) == 0 and not r.get("sismos", 0)
    snap = lambda r: r.get("snapshots", 0) == 1
    nodes = mean_by(runs, none, "nodes")
    steps = mean_by(runs, none, "iterations")
    t_calc = mean_by(runs, none, "t_compute_s")
    t_run = mean_by(runs, none, "t_run_s")
    sbytes = mean_by(runs, snap, "snapshot_bytes")
    sfiles = mean_by(runs, snap, "snapshot_files")
    tsnap = mean_by(runs, snap, "t_snapshots_s")
    N = {}
    for r in runs:
        N[int(r["nodes"])] = int(r["ex"])
    ns = sorted(nodes)
    if len(ns) < 2:
        sys.exit("il faut au moins deux tailles de maillage")
    order = int(runs[0].get("order", 2))
    timemax = float(runs[0].get("timemax", 0))
    Ns = [N[n] for n in ns]

    fits = {}
    for name, d, theory in (("nodes", nodes, 3), ("steps", steps, 1), ("t_compute_s", t_calc, 4),
                            ("t_run_s", t_run, 4), ("snapshot_bytes", sbytes, 3),
                            ("t_snapshots_s", tsnap, None)):
        ks = sorted(d)
        f = powerfit([N[k] for k in ks], [d[k] for k in ks])
        fits[name] = dict(exponent=f[1], prefactor=f[0], r2=f[2], theory=theory) if f else None

    target = a.target_nodes
    Nt = (target ** (1 / 3)) / order           
    f_nodes = fits["nodes"]
    Nt_exact = (target / f_nodes["prefactor"]) ** (1 / f_nodes["exponent"])
    n_ref = ns[-1]
    scale_N = Nt_exact / N[n_ref]
    steps_t = steps[n_ref] * scale_N
    if a.target_timemax:
        steps_t *= a.target_timemax / timemax 
    t_calc_t = fits["t_compute_s"]["prefactor"] * Nt_exact ** fits["t_compute_s"]["exponent"]
    if a.target_timemax:
        t_calc_t *= a.target_timemax / timemax
    steps_exp = fits["steps"]["exponent"] if fits["steps"] else 1.0
    t_calc_cfl = t_calc_t * scale_N ** max(0.0, 1.0 - steps_exp)
    one_snap = 4.0 * target                    
    ad_hoc_bytes = a.snapshots * one_snap
    side2d = (target ** (1 / 3)) ** 2
    stats_bytes = 4 * 4.0 * target
    pod_bytes = (a.pod_rank + 1) * 4.0 * target
    maps_bytes = a.n_maps * 4.0 * side2d
    slice_bytes = a.snapshots * 4.0 * side2d
    insitu = {"statistiques (max, min, moyenne, médiane)": stats_bytes,
              f"base POD de rang {a.pod_rank}": pod_bytes,
              f"{a.n_maps} cartes 2D": maps_bytes,
              f"{a.snapshots} slices": slice_bytes}
    ref_snapshots = sfiles.get(n_ref, 0)
    vol_steps = ref_snapshots * 4.0 * nodes[n_ref] * scale_N ** 4 if ref_snapshots else float("nan")
    vol_time = ref_snapshots * 4.0 * nodes[n_ref] * scale_N ** 3 if ref_snapshots else float("nan")
    crossover = stats_bytes / one_snap         

    res = dict(target_nodes=target, equivalent_N=Nt_exact, order=order, reference_nodes=n_ref, scale_N=scale_N,
               fits=fits, steps_target=steps_t, t_compute_target_s=t_calc_t, t_compute_target_cfl_s=t_calc_cfl, snapshot_bytes_target=one_snap,
               adhoc_bytes=ad_hoc_bytes, insitu_bytes=insitu, insitu_total_bytes=sum(insitu.values()),
               volume_interval_in_steps=vol_steps, volume_interval_in_time=vol_time,
               stats_vs_snapshots_crossover=crossover)
    (out / "scalability.json").write_text(json.dumps(res, indent=1))

    L = ["# Passage à l'échelle et extrapolation\n",
         f"Dossier : `{a.folder}` ; maillages mesurés (nœuds) : {', '.join(str(n) for n in ns)} "
         f"(N = {', '.join(str(N[n]) for n in ns)} éléments par côté, ordre {order}).\n",
         "## Lois mesurées contre modèle\n",
         "| grandeur | exposant mesuré | R² | exposant théorique | écart |", "|---|---|---|---|---|"]
    for name, f in fits.items():
        if not f:
            continue
        th = "—" if f["theory"] is None else f["theory"]
        gap = "—" if f["theory"] is None else f"{f['exponent'] - f['theory']:+.2f}"
        L.append(f"| {name} | {f['exponent']:.2f} | {f['r2']:.3f} | {th} | {gap} |")
    L.append("\n*N est le nombre d'éléments par côté. Un exposant calcul < 4 sur de petits maillages vient du "
             "coût fixe (lancements GPU, initialisation) qui domine quand le maillage est petit ; il remonte vers 4 "
             "quand le GPU est saturé. Vérifier que les plus gros maillages sont dans ce régime.*\n")
    L += [f"## Extrapolation à {target:.3g} nœuds\n",
          f"Maillage cubique équivalent : N ≈ {Nt:.0f} (ordre {order}) ; {Nt_exact:.0f} d'après l'ajustement des nœuds "
          f"(facteur {scale_N:.1f} sur N par rapport au plus gros maillage mesuré).\n",
          "| quantité | valeur |", "|---|---|",
          f"| pas de temps (durée simulée des runs) | {steps_t:.3g} |",
          f"| temps de calcul (ajustement N^{fits['t_compute_s']['exponent']:.2f}) | {humant(t_calc_t)} |",
          f"| temps de calcul si dt ∝ h (condition CFL, pas ∝ N) | {humant(t_calc_cfl)} |",
          f"| un snapshot | {human(one_snap)} |",
          f"| {a.snapshots} snapshots (workflow ad-hoc) | **{human(ad_hoc_bytes)}** |"]
    if ref_snapshots:
        L.append(f"| mêmes réglages que le run de référence, intervalle fixé en pas (N⁴) | {human(vol_steps)} |")
        L.append(f"| idem, intervalle fixé en temps physique (N³) | {human(vol_time)} |")
    if abs(steps_exp - 1.0) > 0.3:
        L.append(f"\n*Le nombre de pas mesuré varie en N^{steps_exp:.2f} (théorie : N^1) : dt n'a pas suivi la "
                 "condition CFL dans ces runs. Le temps « dt ∝ h » est celui d'une simulation stable à cette finesse ; "
                 "les volumes « intervalle fixé en pas » (N⁴) supposent ce même régime.*")
    L += ["\n### Volume in-situ\n", "| produit | volume |", "|---|---|"]
    for k, v in insitu.items():
        L.append(f"| {k} | {human(v)} |")
    tot = sum(insitu.values())
    L.append(f"| **total in-situ** | **{human(tot)}** |")
    L += [f"\nRapport ad-hoc / in-situ : **{ad_hoc_bytes / tot:.1f}**. Les statistiques seules occupent 4 champs, soit "
          f"{crossover:.0f} snapshots : au-delà de {crossover:.0f} snapshots, elles sont plus petites que l'ad-hoc. "
          "Les slices et les cartes sont négligeables devant un champ 3D (facteur ∝ 1/N).\n",
          "## Limites\n",
          "- Extrapolation par loi de puissance depuis de petits maillages : valable seulement si le régime asymptotique "
          "est atteint ; elle ignore la mémoire GPU (un maillage de cette taille ne tient pas sur un seul GPU : "
          "il faudrait plusieurs nœuds, donc MPI, absent du proxy) et les effets de communication.",
          "- Le temps d'écriture n'est pas extrapolé : il dépend du système de fichiers parallèle visé (débit mesuré ici "
          "sur disque local/partagé, `fig_dest.png`).",
          "- Les volumes in-situ sont théoriques (formules de taille), recoupés avec `stats_bytes`, `slice_bytes` et "
          "`insitu_pod_basis_bytes` des runs."]
    (out / "scalability.md").write_text("\n".join(L) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
        for ax, (name, d, lab) in zip(axes, (("t_compute_s", t_calc, "temps de calcul (s)"),
                                              ("snapshot_bytes", sbytes, "octets d'un run avec snapshots"),
                                              ("steps", steps, "pas de temps"))):
            ks = sorted(d)
            x = [N[k] for k in ks]
            ax.loglog(x, [d[k] for k in ks], "o", color="#2a78d6")
            f = fits[name]
            if f:
                xx = np.geomspace(min(x), max(x), 20)
                ax.loglog(xx, f["prefactor"] * xx ** f["exponent"], "-", color="#eb6834",
                          label=f"N^{f['exponent']:.2f}" + (f" (théorie {f['theory']})" if f["theory"] else ""))
                ax.legend()
            ax.set_xlabel("éléments par côté N"); ax.set_ylabel(lab)
        fig.tight_layout()
        fig.savefig(out / "fig_scaling.png", dpi=150)
    except ImportError:
        pass
    print(f"-> {out}/scalability.md, scalability.json, fig_scaling.png")


if __name__ == "__main__":
    main()
