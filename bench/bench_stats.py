#!/usr/bin/env python3
"""Pilote unique des benchmarks du TP2 : sorties brutes, slices, ad-hoc contre in-situ.

Remplace l'ancien bench_stats.py (modes no_stats/in_situ/ad-hoc/both, mesures par regex
sur la sortie standard, une seule répétition) et la boucle de bench.sh. Un seul pipeline :

  1. une TABLE DE CAS (build_cases) : maillage, snapshots, slices, récepteurs, analyses
     in-situ, analyses ad-hoc, comparaisons de précision ;
  2. pour chaque cas et chaque répétition : le programme est lancé avec --metrics-file
     (JSON écrit par le C++, source unique des temps et volumes), puis `sync` est chronométré,
     puis les analyses ad-hoc (scripts Python) et les comparaisons de précision ;
  3. tout est FUSIONNÉ dans un seul JSON par run (<scénario>__<config>__r<k>.json) :
     clés du C++, plus sync_s, t_adhoc_*_s, adhoc_<analyse>_*, err_* ;
  4. all.csv : l'union de tous les runs. bench_report.py lit les JSON et fait le rapport.

Mêmes définitions des temps pour tous les scénarios :
  t_run_s     boucle en temps du programme (calcul + sorties + analyses in-situ)
  sync_s      vidage du cache vers le disque après le run
  t_adhoc_*   analyses ad-hoc (lecture, calcul, tracé mesurés dans le script ; wall = durée
              totale du processus Python, imports compris)
  t_eff       t_run + sync + t_adhoc_wall = coût de TOUT le workflow

Scénarios (--scenarios, défaut : tous)
  mode interval rcv mesh dest      coût des sorties brutes (snapshots, sismos), selon le type,
                                   la fréquence, le nombre de récepteurs, la taille, le disque
  slices                           étape 3 : slice écrite en cours de run contre snapshot complet
  wf_stats wf_moments wf_ml wf_var étape 4, snapshots : même analyse en ad-hoc et en in-situ
  wf_sismo                         étape 4, sismogrammes (conclusion séparée)
  precision                        étape 4 : écart in-situ (chaque pas) / ad-hoc selon l'intervalle

Exemples
  python3 bench/bench_stats.py --list
  python3 bench/bench_stats.py --bin build/bin/semproxy --out bench_results/essai --quick --where host
  python3 bench/bench_stats.py --scenarios wf_stats slices --reps 3 --only 'M_'
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ANALYSIS = ROOT / "analysis"


# =============================================================================
# 1. Table des cas
# =============================================================================
@dataclass(frozen=True)
class Case:
    scen: str
    cfg: str
    mesh: tuple
    snap: int = 0              # snapshots tous les `snap` pas (0 : aucun)
    nrcv: int = 0              # récepteurs (0 : le récepteur unique par défaut, non sauvé)
    dest: str = "local"        # local | shared : où écrire les sorties
    slice: int = 0             # slices tous les `slice` pas (0 : aucune)
    stats: int = -1            # --stats : intervalle (-1 : off ; 0 : celui des snapshots)
    insitu: tuple = ()         # istats istats-host vel svd maps kmK podR var
    k: int = 0                 # intervalle des analyses in-situ (0 : celui des snapshots)
    adhoc: tuple = ()          # desc hist ml var sismo slice-full slice-only slice-check
    compare: tuple = ()        # stats insitu : mesure de précision après le run
    sismos_save: bool = True   # False : sismos gardés en mémoire (analyses in-situ seules)


class Ctx:
    """Paramètres qui fixent la taille du benchmark (--quick : tailles de test)."""

    def __init__(self, a):
        q = a.quick
        self.timemax = a.timemax if a.timemax else (0.3 if q else 1.5)
        n = {"S": 8, "M": 10, "L": 12} if q else {"S": 40, "M": 70, "L": 100}
        if a.sizes:
            n = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.sizes.split(",")}
        self.sizes = {name: (v, v, v) for name, v in n.items()}
        self.ref = (10, 10, 10) if q else (100, 50, 50)
        self.K = 10 if q else 50                    # intervalle de référence
        self.intervals = [5, 10, 20] if q else [10, 25, 50, 100, 250, 500]
        self.rcvs = [1, 5, 12] if q else [1, 10, 100, 1000]
        self.R = 3 if q else 10                     # récepteurs du scénario « mode »
        self.wf_rcvs = [4, 12] if q else [10, 100, 1000]
        self.prec_intervals = [5, 10, 20, 40] if q else [10, 25, 50, 100, 250]
        self.shared_k = 10


def build_cases(c):
    out = []
    ref, K = c.ref, c.K
    mid = c.sizes[sorted(c.sizes, key=lambda s: c.sizes[s])[len(c.sizes) // 2]]

    # --- sorties brutes (ex-bench.sh) ------------------------------------------------
    out += [Case("mode", "none", ref),
            Case("mode", f"snap{K}", ref, snap=K),
            Case("mode", f"sismo{c.R}", ref, nrcv=c.R),
            Case("mode", "both", ref, snap=K, nrcv=c.R)]
    out += [Case("interval", f"i{k}", ref, snap=k) for k in c.intervals]
    out += [Case("rcv", f"r{n}", ref, nrcv=n) for n in c.rcvs]
    for name, mesh in c.sizes.items():
        out += [Case("mesh", f"{name}_none", mesh), Case("mesh", f"{name}_snap", mesh, snap=K)]
    out += [Case("dest", "local", ref, snap=c.shared_k),
            Case("dest", "shared", ref, snap=c.shared_k, dest="shared")]

    # --- étape 3 : slices --------------------------------------------------------------
    for name, mesh in c.sizes.items():
        out += [Case("slices", f"{name}_full", mesh, snap=K, adhoc=("slice-full",)),
                Case("slices", f"{name}_slice", mesh, slice=K, adhoc=("slice-only",)),
                Case("slices", f"{name}_both", mesh, snap=K, slice=K, adhoc=("slice-check",))]

    # --- étape 4, snapshots : même analyse en ad-hoc et en in-situ ------------------------
    for name, mesh in c.sizes.items():
        # max, min, moyenne, médiane par nœud (--stats  /  visu/descriptive_statistics.py)
        out += [Case("wf_stats", f"{name}_adhoc", mesh, snap=K, adhoc=("desc",)),
                Case("wf_stats", f"{name}_insitu_k{K}", mesh, stats=K),
                Case("wf_stats", f"{name}_insitu_k1", mesh, stats=1),
                Case("wf_stats", f"{name}_both_k{K}", mesh, snap=K, stats=K, adhoc=("desc",), compare=("stats",)),
                Case("wf_stats", f"{name}_both_k1", mesh, snap=K, stats=1, adhoc=("desc",), compare=("stats",))]
        # moments, histogrammes en flux (--insitu-stats  /  adhoc_histograms.py)
        out += [Case("wf_moments", f"{name}_adhoc", mesh, snap=K, adhoc=("hist",)),
                Case("wf_moments", f"{name}_insitu", mesh, insitu=("istats",), k=K),
                Case("wf_moments", f"{name}_both", mesh, snap=K, insitu=("istats",), k=K,
                     adhoc=("hist",), compare=("insitu",))]
        # POD, vitesse, cartes, k-means (--insitu-pod-rank ... / adhoc_ml.py)
        ml = ("pod8", "vel", "maps", "km3")
        out += [Case("wf_ml", f"{name}_adhoc", mesh, snap=K, adhoc=("ml",)),
                Case("wf_ml", f"{name}_insitu", mesh, insitu=ml, k=K),
                Case("wf_ml", f"{name}_both", mesh, snap=K, insitu=ml, k=K, adhoc=("ml",),
                     compare=("insitu",))]
        # variance : trois algorithmes (--insitu-var-compare / adhoc_variance.py)
        out += [Case("wf_var", f"{name}_adhoc", mesh, snap=K, adhoc=("var",)),
                Case("wf_var", f"{name}_insitu", mesh, insitu=("var",), k=K)]

    # --- étape 4, sismogrammes : conclusion séparée ------------------------------------------
    for n in c.wf_rcvs:
        full = ("istats", "vel", "svd")
        out += [Case("wf_sismo", f"n{n}_adhoc", mid, nrcv=n, adhoc=("sismo",)),
                Case("wf_sismo", f"n{n}_insitu", mid, nrcv=n, sismos_save=False, insitu=full, k=K),
                Case("wf_sismo", f"n{n}_insitu_svd", mid, nrcv=n, sismos_save=False, insitu=("svd",), k=K),
                Case("wf_sismo", f"n{n}_both", mid, nrcv=n, insitu=full, k=K, adhoc=("sismo",),
                     compare=("insitu",))]

    # --- étape 4, précision : écart selon l'intervalle des snapshots -----------------------------
    for k in c.prec_intervals:
        out.append(Case("precision", f"k{k}", mid, snap=k, stats=1, compare=("stats",)))
    return out


SCENARIOS = ["mode", "interval", "rcv", "mesh", "dest", "slices",
             "wf_stats", "wf_moments", "wf_ml", "wf_var", "wf_sismo", "precision"]


# =============================================================================
# 2. Lancement d'un run
# =============================================================================
def rcv_file(res, n):
    f = res / f"rcv_{n}.txt"
    if not f.exists():
        rnd = random.Random(42)
        f.write_text("".join(f"{100 + rnd.random() * 1800:.1f} {100 + rnd.random() * 1800:.1f} "
                             f"{100 + rnd.random() * 1800:.1f}\n" for _ in range(n)))
    return f


def insitu_flags(case, out, where):
    f = []
    if not case.insitu:
        return f
    f += ["--insitu-folder", str(out / "insitu")]
    if case.k > 0:
        f += ["--insitu-interval", str(case.k)]
    for t in case.insitu:
        if t == "istats":
            f += ["--insitu-stats", "--insitu-where", where]
        elif t == "istats-host":
            f += ["--insitu-stats", "--insitu-where", "host"]
        elif t == "vel":
            f.append("--insitu-velocity")
        elif t == "svd":
            f.append("--insitu-sismo-svd")
        elif t == "maps":
            f.append("--insitu-maps")
        elif t == "var":
            f.append("--insitu-var-compare")
        elif t.startswith("km"):
            f += ["--insitu-kmeans", t[2:]]
        elif t.startswith("pod"):
            f += ["--insitu-pod-rank", t[3:]]
            if "insitu" in case.compare:
                f.append("--insitu-modes")      # nécessaire aux angles entre sous-espaces
        else:
            raise ValueError(f"analyse in-situ inconnue : {t}")
    return f


def build_args(case, out, label, json_path, ctx, res, where):
    ex, ey, ez = case.mesh
    a = ["--ex", str(ex), "--ey", str(ey), "--ez", str(ez), "--timemax", str(ctx.timemax),
         "--metrics-file", str(json_path), "--run-label", label]
    a += [f"--snapshots={'true' if case.snap > 0 else 'false'}",
          "--snap-interval", str(case.snap or case.k or 10)]     # toujours > 0 (validation)
    if case.snap > 0:
        a += ["--snap-folder", str(out / "snap")]
    if case.slice > 0:
        a += ["--slice", "--slice-interval", str(case.slice), "--slice-folder", str(out / "slices")]
    if case.stats >= 0:
        a += ["--stats=true", "--stats-interval", str(case.stats)]
    else:
        a += ["--stats=false"]
    if case.nrcv > 0:
        a += ["--receivers-file", str(rcv_file(res, case.nrcv)), "--sismo-folder", str(out / "sismo")]
        if not case.sismos_save:
            a += ["--sismos-save=false"]
    a += insitu_flags(case, out, where)
    return a


def timed_sync():
    t = time.perf_counter()
    subprocess.run(["sync"], check=False)
    return time.perf_counter() - t


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def adhoc_plan(tok, case, out):
    """-> (commande, [fichiers de temps produits])."""
    snap, sis, slc, ad = out / "snap", out / "sismo", out / "slices", out / "adhoc"
    A = ANALYSIS
    if tok == "desc":
        t = out / "timings_desc.json"
        return [PY, ROOT / "visu" / "descriptive_statistics.py", "--snapshot-dir", snap, "--no-show",
                "--metrics-file", t], [("", t)]
    if tok in ("hist", "ml", "var"):
        script = {"hist": "adhoc_histograms.py", "ml": "adhoc_ml.py", "var": "adhoc_variance.py"}[tok]
        name = {"hist": "histograms", "ml": "ml", "var": "variance"}[tok]
        cmd = [PY, A / script, "--snap-dir", snap, "--out", ad]
        if case.nrcv > 0 and case.sismos_save:
            cmd += ["--sismo-dir", sis]
        return cmd, [("", ad / f"timings_{name}.json")]
    if tok == "sismo":
        return [PY, A / "adhoc_sismos.py", "--sismo-dir", sis, "--out", ad], [("", ad / "timings_sismos.json")]
    if tok == "slice-full":
        return [PY, A / "adhoc_slices.py", "--snap-dir", snap, "--out", ad], [("", ad / "timings_slices_full.json")]
    if tok == "slice-only":
        return [PY, A / "adhoc_slices.py", "--slice-dir", slc, "--out", ad], [("", ad / "timings_slices_slice.json")]
    if tok == "slice-check":
        return ([PY, A / "adhoc_slices.py", "--snap-dir", snap, "--slice-dir", slc, "--out", ad],
                [("full", ad / "timings_slices_full.json"), ("slice", ad / "timings_slices_slice.json")])
    raise ValueError(f"analyse ad-hoc inconnue : {tok}")


def run_py(cmd, cwd, log):
    env = dict(os.environ, MPLBACKEND="Agg")
    t = time.perf_counter()
    with open(log, "a") as f:
        f.write("$ " + " ".join(str(x) for x in cmd) + "\n")
        p = subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, text=True, stdout=f,
                           stderr=subprocess.STDOUT, check=False)
    return p.returncode, time.perf_counter() - t


def safe(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def flatten_compare_stats(j):
    r = {}
    for k in ("max", "min", "mean", "median"):
        v = j.get(k)
        if v:
            r[f"err_stats_{k}_rel"] = v["rel_amp_max"]
            r[f"err_stats_{k}_abs"] = v["abs_max"]
            r[f"stats_{k}_nodes_differing"] = v["nodes_differing_fraction"]
    r["stats_snapshots_compared"] = j.get("n_snapshots")
    return r


def flatten_compare_insitu(j):
    r = {}
    for name, key in (("snapshots", "err_snap_stats"), ("sismos", "err_sismo_stats")):
        t = j.get(name)
        if t:
            r[key] = max(v["max_err_vs_scale"] for v in t.values())
    pod = j.get("pod") or {}
    if "sigma_rel_err_max_first5" in pod:
        r["err_pod_sigma"] = pod["sigma_rel_err_max_first5"]
    if pod.get("max_principal_angle_deg"):
        r["err_pod_angle_deg"] = max(pod["max_principal_angle_deg"].values())
    for name in ("snapshots", "sismos"):
        v = safe(j, "velocity", name)
        if v:
            r[f"err_vel_{name}_ms"] = abs(v["diff"])
            r[f"err_vel_{name}_sigma"] = abs(v["diff_in_stderr"])
    svd = j.get("sismo_svd")
    if svd and svd.get("rel_err"):
        r["err_svd_sigma"] = max(svd["rel_err"][:5])
    maps = j.get("maps")
    if maps:
        r["err_maps_maxabs"] = maps["maxabs_max_rel_err"]
        r["maps_tfirst_same"] = maps["tfirst_identical_fraction"]
    km = j.get("kmeans_maps")
    if km:
        r["kmeans_ari"] = km["ari"]
    return r


def run_case(case, rep, ctx, res, args):
    cid = f"{case.scen}__{case.cfg}__r{rep}"
    label = f"{case.scen}:{case.cfg}:r{rep}"
    base = ctx.shared if case.dest == "shared" else ctx.local
    out = base / cid
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    json_path, log = res / f"{cid}.json", res / f"{cid}.log"
    cmd = [str(args.bin)] + build_args(case, out, label, json_path, ctx, res, args.where)
    if args.dry_run:
        print("  " + " ".join(cmd))
        return True

    timed_sync()                                    # état disque propre avant le run
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        p = subprocess.run(cmd, cwd=out, stdout=f, stderr=subprocess.STDOUT, check=False)
    if p.returncode != 0 or not json_path.exists():
        with open(res / "failed.txt", "a") as f:
            f.write(f"ECHEC : {cid} (code {p.returncode}, voir {log})\n")
        shutil.rmtree(out, ignore_errors=True)
        return False
    rec = read_json(json_path)
    rec["sync_s"] = timed_sync()                    # vidage du cache : coût réel des écritures
    rec.update({"case_adhoc": "+".join(case.adhoc), "case_insitu": "+".join(case.insitu),
                "case_compare": "+".join(case.compare), "case_dest": case.dest, "case_k": case.k})

    # --- analyses ad-hoc (scripts Python) ------------------------------------------------
    tot = {"read": 0.0, "compute": 0.0, "plot": 0.0, "write": 0.0, "bytes": 0, "wall": 0.0}
    failed = []
    for tok in case.adhoc:
        cmd_a, timings = adhoc_plan(tok, case, out)
        rc, wall = run_py(cmd_a, out, log)
        key = tok.replace("-", "_")
        rec[f"adhoc_{key}_wall_s"] = wall
        tot["wall"] += wall
        if rc != 0:
            failed.append(tok)
            continue
        for sub, path in timings:
            t = read_json(path) or {}
            k = f"adhoc_{key}" + (f"_{sub}" if sub else "")
            vals = {"read": t.get("read_s", 0.0), "compute": t.get("compute_s", 0.0),
                    "plot": t.get("plot_s", 0.0), "write": t.get("write_s", 0.0),
                    "bytes": t.get("bytes_read", 0)}
            for name, v in vals.items():
                rec[f"{k}_{name}" + ("" if name == "bytes" else "_s")] = v
                tot[name] += v
    for name in ("read", "compute", "plot", "write", "wall"):
        rec[f"t_adhoc_{name}_s"] = tot[name]
    rec["adhoc_bytes_read"] = tot["bytes"]
    if failed:
        rec["adhoc_failed"] = "+".join(failed)

    # --- précision ----------------------------------------------------------------------
    interval = case.k or case.snap or 10
    for tok in case.compare:
        if tok == "stats":
            cmd_c = [PY, ANALYSIS / "compare_stats.py", "--snap-dir", out / "snap", "--stats-dir", out,
                     "--out", out / "cmp_stats", "--stats-interval", case.stats]
            rc, _ = run_py(cmd_c, out, log)
            j = read_json(out / "cmp_stats" / "compare_stats.json") if rc == 0 else None
            if j:
                rec.update(flatten_compare_stats(j))
        elif tok == "insitu":
            cmd_c = [PY, ANALYSIS / "compare_insitu.py", "--insitu-dir", out / "insitu",
                     "--adhoc-dir", out / "adhoc", "--out", out / "cmp_insitu", "--interval", interval]
            if (out / "snap").exists():
                cmd_c += ["--snap-dir", out / "snap"]
            rc, _ = run_py(cmd_c, out, log)
            j = read_json(out / "cmp_insitu" / "insitu_vs_adhoc.json") if rc == 0 else None
            if j:
                rec.update(flatten_compare_insitu(j))
        if rc != 0:
            failed.append("compare-" + tok)
            rec["adhoc_failed"] = "+".join(failed)

    if failed:
        with open(res / "failed.txt", "a") as f:
            f.write(f"ANALYSE EN ECHEC : {cid} : {' '.join(failed)} (voir {log})\n")
    json_path.write_text(json.dumps(rec, indent=1))
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)
    return True


# =============================================================================
# 3. Programme principal
# =============================================================================
def write_all_csv(res):
    rows, keys = [], []
    for p in sorted(res.glob("*__*__r*.json")):
        r = read_json(p)
        if not r or len(str(r.get("label", "")).split(":")) != 3:
            continue
        rows.append(r)
        keys += [k for k in r if k not in keys]
    if rows:
        with open(res / "all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=ROOT / "build" / "bin" / "semproxy")
    ap.add_argument("--out", type=Path, help="dossier de résultats (défaut : bench_results/<job SLURM ou local>)")
    ap.add_argument("--scenarios", nargs="+", default=["all"], help=f"parmi {' '.join(SCENARIOS)} (défaut : all)")
    ap.add_argument("--only", help="regex sur « scénario:config » pour ne garder que quelques cas")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timemax", type=float, default=0.0, help="durée simulée, s (défaut 1.5 ; 0.3 avec --quick)")
    ap.add_argument("--quick", action="store_true", help="petits maillages, pour vérifier que tout tourne")
    ap.add_argument("--sizes", help="maillages cubiques de référence, ex. S=40,M=70,L=100")
    ap.add_argument("--where", default="gpu", choices=["gpu", "host"],
                    help="où --insitu-stats calcule ses moments (host obligatoire pour un build sans Kokkos)")
    ap.add_argument("--local-dir", type=Path, help="sorties « local » (défaut : $TMPDIR/bench_out_<job>)")
    ap.add_argument("--shared-dir", type=Path, help="sorties « shared » (défaut : <dépôt>/bench_out_<job>)")
    ap.add_argument("--keep", action="store_true", help="garde les fichiers de sortie de chaque run")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--list", action="store_true", help="liste les cas et s'arrête")
    ap.add_argument("--dry-run", action="store_true", help="affiche les commandes du programme sans rien lancer")
    args = ap.parse_args()

    ctx = Ctx(args)
    cases = build_cases(ctx)
    wanted = SCENARIOS if args.scenarios == ["all"] else args.scenarios
    bad = [s for s in wanted if s not in SCENARIOS]
    if bad:
        ap.error(f"scénario inconnu : {bad}")
    cases = [c for c in cases if c.scen in wanted]
    if args.only:
        cases = [c for c in cases if re.search(args.only, f"{c.scen}:{c.cfg}")]
    if args.list:
        for c in cases:
            print(f"{c.scen:11s} {c.cfg:18s} mesh={'x'.join(map(str, c.mesh)):11s} snap={c.snap:<4d} slice={c.slice:<4d} "
                  f"rcv={c.nrcv:<5d} stats={c.stats:<3d} insitu={'+'.join(c.insitu) or '-':22s} "
                  f"adhoc={'+'.join(c.adhoc) or '-':12s} cmp={'+'.join(c.compare) or '-'}")
        print(f"{len(cases)} cas")
        return
    if not cases:
        sys.exit("aucun cas sélectionné")
    if not args.bin.exists() and not args.dry_run:
        sys.exit(f"binaire introuvable : {args.bin}")

    job = os.environ.get("SLURM_JOB_ID", "local")
    res = (args.out or ROOT / "bench_results" / job).resolve()
    ctx.local = (args.local_dir or Path(os.environ.get("TMPDIR", "/tmp")) / f"bench_out_{job}").resolve()
    ctx.shared = (args.shared_dir or ROOT / f"bench_out_{job}").resolve()
    args.bin = args.bin.resolve()
    for d in (res, ctx.local, ctx.shared):
        d.mkdir(parents=True, exist_ok=True)
    (res / "bench_config.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "timemax": ctx.timemax,
         "sizes": ctx.sizes, "cases": [asdict(c) for c in cases]}, indent=1))

    total = len(cases) * args.reps
    print(f"Benchmark : {len(cases)} configurations x {args.reps} répétitions = {total} runs -> {res}")
    if not args.no_warmup and not args.dry_run:
        print("Chauffe...")
        subprocess.run([str(args.bin), "--ex", "12", "--ey", "12", "--ez", "12", "--timemax", "0.05",
                        "--snapshots=false"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    k = 0
    try:
        for rep in range(1, args.reps + 1):
            for c in cases:
                k += 1
                print(f"[{k}/{total}] {time.strftime('%H:%M:%S')}  {c.scen} / {c.cfg}  (rep {rep})", flush=True)
                try:
                    run_case(c, rep, ctx, res, args)
                except Exception as e:                       # un cas ne doit pas arrêter le bench
                    with open(res / "failed.txt", "a") as f:
                        f.write(f"EXCEPTION : {c.scen}:{c.cfg}:r{rep} : {e!r}\n")
                    print(f"   ECHEC : {e!r}", flush=True)
    finally:
        write_all_csv(res)
        for d in (ctx.local, ctx.shared):
            try:
                d.rmdir()
            except OSError:
                pass
    nfail = len((res / "failed.txt").read_text().splitlines()) if (res / "failed.txt").exists() else 0
    print(f"Terminé : {len(list(res.glob('*__*__r*.json')))} runs dans {res}" + (f" ({nfail} échec(s), voir failed.txt)" if nfail else ""))
    print(f"Rapport : python3 bench/bench_report.py {res}")


if __name__ == "__main__":
    main()
