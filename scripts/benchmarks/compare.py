"""Run and compare real ad-hoc and in-situ TP2 measurements."""

import argparse
from html import escape
import json
import math
from pathlib import Path
import subprocess
from statistics import fmean
import sys
from time import perf_counter

from common import (CASES, check_storage, finish_campaign, finish_trial, get_sizes, load_config,
                    run_command, start_campaign, summarize, write_csv)
from estimate_storage import estimate, raw_run_bytes


FIELDS = (
    "minimum_pressure", "maximum_pressure", "maximum_absolute_pressure",
    "mean_pressure", "pressure_variance",
)
OPERATIONS = ("write", "read", "analysis")
COLORS = {"write": "#2878b5", "read": "#2b9348", "analysis": "#e58525"}
STYLES = {"ad-hoc": "-", "in-situ": "--"}
MARKERS = {"ad-hoc": "o", "in-situ": "^"}


def number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Valeur absente ou invalide : {label}")
    return float(value)


def nested(report, *keys):
    value = report
    for key in keys:
        value = value[key]
    return number(value, ".".join(keys))


def read_run(directory, kind, mode, wall_seconds, size, config, interval):
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    sim = report["simulation"]
    if sim.get("outputs") != kind:
        raise ValueError("Recompiler semproxy : outputs dans metrics.json doit correspondre au workflow")
    insitu = mode == "in-situ"
    if (report["in_situ"] is not None) != insitu:
        raise ValueError("Mode incorrect dans metrics.json")
    filename = "statistics_in-situ.json" if insitu else "statistics_ad-hoc.json"
    stats = json.loads((directory / filename).read_text(encoding="utf-8"))
    other = "sismograms" if kind == "snapshots" else "snapshots"
    if stats.get(other) is not None or not stats.get(kind):
        raise ValueError("Les sorties ne sont pas isolées")
    samples = sim["sample_count"]
    if type(samples) is not int or samples <= 0:
        raise ValueError("Nombre de pas physiques invalide")
    rows = stats[kind]["per_snapshot" if kind == "snapshots" else "per_receiver"]
    if not rows:
        raise ValueError("Statistiques vides")
    if kind == "snapshots":
        if [r["timestep_index"] for r in rows] != list(range(0, samples, interval)):
            raise ValueError("Pas analysés incorrects")
        # An integer keeps the existing cubic cases; a triplet supports weak scaling.
        dimensions = (size, size, size) if isinstance(size, int) else size
        nodes = math.prod(n * config["parameters"]["order"] + 1 for n in dimensions)
        if any(r["node_count"] != nodes or not math.isfinite(r["time_seconds"]) for r in rows):
            raise ValueError("Métadonnées de snapshots incorrectes")
    elif any(r["receiver_index"] != i or r["sample_count"] != samples
             for i, r in enumerate(rows)):
        raise ValueError("Métadonnées des récepteurs incorrectes")
    if any(not math.isfinite(r[key]) for r in rows for key in FIELDS):
        raise ValueError("Statistiques non finies")
    prefix = "snapshot" if kind == "snapshots" else "sismogram"
    raw_mb = nested(report, "simulation", prefix + "_mb")
    raw_write = nested(report, "simulation", prefix + "_write_seconds")
    if nested(report, "simulation", ("sismogram" if kind == "snapshots" else "snapshot") + "_mb") != 0:
        raise ValueError("Données brutes de l'autre workflow présentes")
    measurements = {
        "workflow_seconds": number(wall_seconds, "workflow_seconds"),
        "simulation_seconds": nested(report, "simulation", "total_seconds"),
        "compute_seconds": nested(report, "simulation", "compute_seconds"),
        "write_raw_seconds": raw_write,
        "raw_mb": raw_mb,
    }
    timing = report["in_situ"] if insitu else report["ad_hoc"]["statistics"]
    if insitu:
        if raw_mb != 0 or raw_write != 0 or (directory / "sismos.bin").exists() or (directory / "snapshots").exists():
            raise ValueError("Données brutes présentes en in-situ")
        measurements["read_seconds"] = 0.0
    else:
        measurements["read_seconds"] = number(timing[kind]["read_seconds"], "read_seconds")
    measurements["analysis_seconds"] = number(timing[kind]["analysis_seconds"], "analysis_seconds")
    measurements["write_statistics_seconds"] = number(timing["output_file"]["write_seconds"], "write_statistics_seconds")
    measurements["statistics_mb"] = number(timing["output_file"]["size_mb"], "statistics_mb")
    if round(measurements["statistics_mb"] * 1e6) != (directory / filename).stat().st_size:
        raise ValueError("Taille du JSON incohérente")
    measurements["write_seconds"] = raw_write + measurements["write_statistics_seconds"]
    measurements["total_mb"] = raw_mb + measurements["statistics_mb"]
    return measurements, stats, samples


def compare_statistics(a, b, kind, case, size, repeat):
    key = "per_snapshot" if kind == "snapshots" else "per_receiver"
    left, right = a[kind][key], b[kind][key]
    if len(left) != len(right):
        raise ValueError("Nombre de résultats différent")
    result = []
    metadata = ("timestep_index", "node_count") if kind == "snapshots" else ("receiver_index", "sample_count")
    for index, (x, y) in enumerate(zip(left, right)):
        if any(x[name] != y[name] for name in metadata):
            raise ValueError("Instants ou dimensions incompatibles")
        for name in FIELDS:
            va, vb = x[name], y[name]
            if not all(map(math.isfinite, (va, vb))):
                raise ValueError("Résultat non fini")
            result.append({"data": kind, "case": case, "elements": size,
                           "repeat": repeat, "index": index, "statistic": name,
                           "ad_hoc": va, "in_situ": vb, "absolute_error": abs(va-vb)})
    return result


def precision_row(dense, case, size, interval, samples):
    """Isolate sampling error on one trajectory, starting at solver index zero."""
    full = dense["snapshots"]["per_snapshot"]
    if not full or [r["timestep_index"] for r in full] != list(range(samples)):
        raise ValueError("Référence temporelle incompatible")
    rows = full[::interval]
    reference_peak = max(r["maximum_absolute_pressure"] for r in full)
    peak = max(r["maximum_absolute_pressure"] for r in rows)
    reference_mean = fmean(r["mean_pressure"] for r in full)
    mean = fmean(r["mean_pressure"] for r in rows)
    return {"case": case, "elements": size, "interval_steps": interval,
            "source": "in-situ" if interval == 1 else "subsampled-in-situ",
            "analyzed_snapshots": len(rows), "reference_snapshots": len(full),
            "maximum_absolute_pressure": peak,
            "reference_maximum_absolute_pressure": reference_peak,
            "peak_loss_percent": 100 * (reference_peak - peak) / reference_peak if reference_peak else None,
            "temporal_mean_pressure": mean,
            "reference_temporal_mean_pressure": reference_mean,
            "temporal_mean_absolute_error": abs(mean - reference_mean)}


def sampling_validation_row(reference, ad_hoc, repeat, samples):
    """Compare one real trial with the full and subsampled in-situ trajectory."""
    rows = ad_hoc["snapshots"]["per_snapshot"]
    k = reference["interval_steps"]
    if samples != reference["reference_snapshots"] or (
            [r["timestep_index"] for r in rows] != list(range(0, samples, k))):
        raise ValueError(f"Instants ad-hoc incompatibles avec la référence pour l'essai {repeat}")
    result = {"case": reference["case"], "elements": reference["elements"], "repeat": repeat,
              "interval_steps": k, "reference_snapshots": samples, "analyzed_snapshots": len(rows)}
    for metric, measured in (
        ("maximum_absolute_pressure", max(r["maximum_absolute_pressure"] for r in rows)),
        ("temporal_mean_pressure", fmean(r["mean_pressure"] for r in rows)),
    ):
        full = reference[f"reference_{metric}"]
        sampled = reference[metric]
        result[f"full_{metric}"] = full
        result[f"subsampled_{metric}"] = sampled
        result[f"ad_hoc_{metric}"] = measured
        result[f"abs_diff_full_subsampled_{metric}"] = abs(full - sampled)
        result[f"abs_diff_subsampled_ad_hoc_{metric}"] = abs(sampled - measured)
        result[f"abs_diff_full_ad_hoc_{metric}"] = abs(full - measured)
    return result


def comparison_summary(records):
    groups = {}
    for record in records:
        key = (record["data"], record["case"], record["elements"], record["mode"])
        groups.setdefault(key, []).append(record)
    return [{"data": kind, "case": case, "elements": size, "mode": mode,
             "metric": metric,
             "unit": "MB" if metric.endswith("_mb") else "s",
             **summarize(row["measurements"][metric] for row in group)}
            for (kind, case, size, mode), group in sorted(groups.items())
            for metric in group[0]["measurements"]]


def plot_results(summary, output, config, plt):
    labels = {"read_seconds": "Lecture brute", "write_raw_seconds": "Écriture brute",
              "write_statistics_seconds": "Écriture des statistiques", "analysis_seconds": "Calcul des statistiques"}
    colors = dict(zip(labels, ("#2b9348", "#2878b5", "#9467bd", "#e58525")))
    titles = {"snapshots": "Snapshots", "sismograms": "Sismogrammes"}
    def curve(ax, selected, metric, mode, color, label, log=False):
        rows = sorted((r for r in selected if r["metric"] == metric and r["mode"] == mode
                       and (not log or r["median"] > 0)), key=lambda r: r["elements"])
        if rows:
            ax.plot([r["elements"] for r in rows], [r["median"] for r in rows],
                    linestyle=STYLES[mode], marker=MARKERS[mode], color=color, label=label)
    k = config["parameters"]["snap-time-interval"]
    for kind, title in titles.items():
        selected = [r for r in summary if r["data"] == kind]
        if not selected:
            continue
        cadence = f"mêmes champs analysés, k={k}" if kind == "snapshots" else "mêmes récepteurs, chaque pas"
        fig, ax = plt.subplots(figsize=(12, 6))
        for metric, label in labels.items():
            for mode in STYLES:
                curve(ax, selected, metric, mode, colors[metric], f"{label} — {mode}", log=True)
        ax.set_yscale("log")
        ax.set(xlabel="Éléments par direction N", ylabel="Temps médian sur une simulation (s, log)",
               title=f"{title} : coûts détaillés — {cadence}")
        ax.grid(alpha=.25, which="both"); ax.legend(fontsize=8, handlelength=4, ncol=2)
        fig.text(.5,.02,"Ad-hoc : continu + ronds ; in-situ : discontinu + triangles.\n"
                 "Lecture et écriture brutes in-situ : 0 s, hors axe log. Lecture en mémoire incluse dans le calcul.",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.1,1,1)); fig.savefig(output/f"costs_{kind}.svg"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10,5))
        for mode, color in (("ad-hoc","#2878b5"),("in-situ","#e58525")):
            curve(ax,selected,"workflow_seconds",mode,color,mode)
        ax.set(xlabel="Éléments par direction N",ylabel="Temps complet médian (s)",
               title=f"Workflow {title.lower()} seul — {cadence}")
        ax.set_ylim(bottom=0); ax.grid(alpha=.25); ax.legend(handlelength=4)
        fig.text(.5,.02,"Simulation + calcul des statistiques + toutes les écritures ; lecture Python en ad-hoc.\n"
                 "Ad-hoc : continu + ronds ; in-situ : discontinu + triangles.",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.1,1,1)); fig.savefig(output/f"total_{kind}.svg"); plt.close(fig)
    kinds = [kind for kind in titles if any(r["data"]==kind for r in summary)]
    fig, axes = plt.subplots(len(kinds),2,figsize=(13,4*len(kinds)),squeeze=False)
    for row, kind in enumerate(kinds):
        selected=[r for r in summary if r["data"]==kind]
        sizes=sorted({r["elements"] for r in selected})
        for col,(metric,label) in enumerate((("write_seconds","Temps d’écriture (s)"),("total_mb","Volume écrit (MB)"))):
            ax=axes[row,col]
            for mode,offset,color in (("ad-hoc",-.18,"#2878b5"),("in-situ",.18,"#e58525")):
                values=[next(r["median"] for r in selected if r["elements"]==size and r["mode"]==mode and r["metric"]==metric) for size in sizes]
                bars=ax.bar([i+offset for i in range(len(sizes))],values,width=.36,label=mode,color=color)
                ax.bar_label(bars,fmt="%.3g",padding=3,fontsize=8)
            ax.set_xticks(range(len(sizes)),sizes)
            ax.set(xlabel="Éléments par direction N",ylabel=label,title=titles[kind])
            ax.margins(y=.2); ax.legend(); ax.grid(axis="y",alpha=.2)
    fig.suptitle("Écritures : ad-hoc = brut + statistiques ; in-situ = statistiques. Médianes des essais.")
    fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(output/"writes.svg"); plt.close(fig)


def plot_peak(dense, sparse, size, k, output, plt):
    fig,ax=plt.subplots(figsize=(11,5))
    rows=dense["snapshots"]["per_snapshot"]
    ax.plot([r["time_seconds"] for r in rows],[r["maximum_absolute_pressure"] for r in rows],
            linestyle="--",label="In-situ : chaque pas")
    rows=sparse["snapshots"]["per_snapshot"]
    ax.plot([r["time_seconds"] for r in rows],[r["maximum_absolute_pressure"] for r in rows],
            linestyle="None",marker="o",label=f"Ad-hoc : un snapshot tous les {k} pas")
    ax.set(xlabel="Temps physique (s)",ylabel="Maximum spatial de |pression|",title=f"Évolution du pic — N={size}")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(output/f"peak_evolution_n{size}.svg"); plt.close(fig)


def plot_precision(precision, output, plt):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    intervals = sorted({row["interval_steps"] for row in precision})
    for ax, metric, label in zip(axes, ("peak_loss_percent", "temporal_mean_absolute_error"),
                                 ("Perte du maximum de |p| (%)",
                                  "Écart absolu de la moyenne temporelle (unités de pression)")):
        for case, marker in zip(CASES, ("o", "s", "^")):
            rows = sorted((r for r in precision if r["case"] == case), key=lambda r: r["interval_steps"])
            if not rows:
                continue
            name = f"{case} (N = {rows[0]['elements']})"
            if rows[0][metric] is None:
                name += " — pic de référence nul, perte indéfinie"
            ax.plot([r["interval_steps"] for r in rows], [r[metric] for r in rows],
                    marker=marker, label=name)
        ax.set(xlabel="Intervalle k (pas de temps)", ylabel=label, xticks=intervals)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Effet de la cadence des snapshots sur une même simulation par taille\n"
                 "Statistiques in-situ aux indices 0, k, 2k… comparées à tous les pas")
    fig.savefig(output / "temporal_precision.svg")
    plt.close(fig)


def html_table(headers, rows):
    def cell(value):
        return escape(f"{value:.8g}" if isinstance(value,float) else str(value))
    return ("<table><thead><tr>"+"".join(f"<th>{cell(v)}</th>" for v in headers)+
            "</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{cell(v)}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>")


def write_html(output, summary, validation, precision, config):
    groups={}
    for r in summary:
        groups.setdefault((r["data"],r["elements"],r["mode"]),{})[r["metric"]]=r["median"]
    totals=html_table(("Données","N","Mode","Temps complet médian (s)","Brut (MB)","Statistiques (MB)"),
        ([kind,n,mode,m["workflow_seconds"],m["raw_mb"],m["statistics_mb"]] for (kind,n,mode),m in sorted(groups.items())))
    operations=html_table(("Données","N","Mode","Lecture brute (s)","Calcul des statistiques (s)","Écriture brute (s)","Écriture des statistiques (s)"),
        ([kind,n,mode,*[m[key] for key in ("read_seconds","analysis_seconds","write_raw_seconds","write_statistics_seconds")]] for (kind,n,mode),m in sorted(groups.items())))
    snapshots = html_table(
        ("N", "Intervalle k", "Instants retenus", "Maximum de |p|", "Perte du pic (%)",
         "Moyenne temporelle de la moyenne spatiale", "Écart absolu de la moyenne"),
        ([r["elements"], r["interval_steps"], r["analyzed_snapshots"], r["maximum_absolute_pressure"],
          r["peak_loss_percent"] if r["peak_loss_percent"] is not None else "Indéfinie (pic nul)",
          r["temporal_mean_pressure"], r["temporal_mean_absolute_error"]] for r in precision))
    names=dict(zip(FIELDS,("Minimum","Maximum","Maximum absolu","Moyenne","Variance")))
    signals=html_table(("N","Récepteur (index 0…)","Statistique","Ad-hoc","In-situ"),
        ([r["elements"],r["index"],names[r["statistic"]],r["ad_hoc"],r["in_situ"]]
         for r in validation if r["data"]=="sismograms" and r["repeat"]==1))
    text=("<!doctype html><html lang='fr'><meta charset='utf-8'><title>Comparaison TP2</title>"
          "<style>body{font-family:sans-serif;margin:2rem}table{border-collapse:collapse;margin:1rem 0}"
          "th,td{border:1px solid #aaa;padding:.5rem;text-align:right}th{background:#eee}</style>"
          "<h1>Comparaison ad-hoc / in-situ</h1>"
          f"<p>{config['repetitions']} essais par taille, type et mode. Champs analysés tous les "
          f"{config['parameters']['snap-time-interval']} pas pour les temps ; récepteurs à chaque pas. "
          "Campagnes indépendantes. Les figures et ce rapport sont générés après les chronomètres.</p>"
          "<h2>1. Temps complet et stockage</h2>"+totals+
          "<h2>2. Détail des opérations — médianes</h2>"+operations+
          "<p>0 signifie une opération absente. Lecture en mémoire incluse dans le calcul. "
          "Écriture brute incluant la préparation de sortie. MB = 1 000 000 octets ; logs et rapports exclus.</p>"
          "<h2>3. Qualité des snapshots selon leur fréquence</h2>"+snapshots+
          "<p>Pour chaque taille de référence, une simulation in-situ à k = 1 fournit les statistiques "
          "de tous les pas, hors médianes des temps. Les indices 0, k, 2k… reproduisent la cadence "
          "ad-hoc sur la même trajectoire. Les écarts mesurent le seul effet de cet échantillonnage. "
          "La moyenne utilise les pressions moyennes signées des instants retenus. "
          "Les figures d’évolution du pic utilisent le premier essai ad-hoc réel et la référence in-situ.</p>"
          "<h2>4. Statistiques des sismogrammes — premier essai</h2>"+signals+
          "<p>Les deux modes échantillonnent les récepteurs à chaque pas. La cadence des snapshots "
          "ne modifie donc pas ces signaux. La variance est en unités de pression au carré, "
          "les autres statistiques en unités de pression. "
          "Les valeurs de chaque essai et les écarts absolus sont dans validation.csv. Aucun seuil d'acceptation. "
          "Python/NumPy et C++/Kokkos peuvent avoir des coûts de calcul différents. "
          "Les transferts GPU/hôte ne sont pas isolés par les chronomètres actuels.</p></html>")
    (output/"statistics.html").write_text(text,encoding="utf-8")


def save_results(output, records, validation, precision):
    write_csv(output/"runs.csv",[{k:v for k,v in r.items() if k!="measurements"}|r["measurements"] for r in records])
    summary=comparison_summary(records)
    write_csv(output/"summary.csv",summary)
    write_csv(output/"validation.csv",validation)
    write_csv(output/"precision.csv",precision)
    return summary


def command(config,size,kind,mode,interval,receivers):
    ex,ey,ez = (size,size,size) if isinstance(size,int) else size
    result=[config["executable"],"--outputs",kind,"--mode",mode,"--ex",str(ex),"--ey",str(ey),"--ez",str(ez),
            "--mesh","cartesian","--method","sem","--implem","makutu"]
    for key,value in config["parameters"].items():
        result.extend([f"--{key}",str(interval if key=="snap-time-interval" else value)])
    if kind=="sismograms":
        result.extend(["--recepteur",str(receivers)])
    elif mode=="ad-hoc":
        result.extend(["--is-snapshots","--snap-folder","snapshots"])
    return result


def execute(config,size,kind,mode,interval,directory,receivers,analyzer):
    required = raw_run_bytes(config, size, kind, interval, extra_step=True) if mode == "ad-hoc" else 0
    check_storage(config, required)
    directory.mkdir()
    start=perf_counter()
    run_command(command(config,size,kind,mode,interval,receivers),directory,"simulation")
    if mode=="ad-hoc":
        args=[sys.executable,str(analyzer)]
        args.extend(["--snapshots","snapshots","--dt",str(config["parameters"]["dt"])] if kind=="snapshots" else ["--sismos","sismos.bin"])
        run_command(args,directory,"analysis")
    elapsed=perf_counter()-start
    return read_run(directory,kind,mode,elapsed,size,config,interval)


def run_extrema_case(config, size, backend, directory):
    interval = config["parameters"]["snap-time-interval"]
    check_storage(config, 0)
    directory.mkdir()
    cmd = command(config, size, "snapshots", "in-situ", interval, None)
    cmd.extend(("--extrema-backend", backend))
    start = perf_counter()
    run_command(cmd, directory, "simulation")
    wall = perf_counter() - start
    _, stats, samples = read_run(directory, "snapshots", "in-situ", wall,
                                 size, config, interval)
    report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    measured = report["extrema_comparison"]
    if measured["backend"] != backend or "cuda" not in measured["execution_space"].lower():
        raise ValueError("La comparaison CPU/GPU exige une simulation CUDA dans les deux cas")
    nodes = (config["parameters"]["order"] * size + 1) ** 3
    calls = len(stats["snapshots"]["per_snapshot"])
    if measured["calls"] != calls:
        raise ValueError("Nombre de mesures des extrema incohérent")
    values = {key: number(measured[key], key) for key in (
        "prepare_seconds", "compute_seconds", "result_seconds", "total_seconds",
        "input_bytes", "result_bytes")}
    if any(type(measured[key]) is not int for key in ("input_bytes", "result_bytes", "calls")):
        raise ValueError("Compteurs d'octets/appels invalides")
    if backend == "cpu" and (measured["input_bytes"] != calls * nodes * 4 or measured["result_bytes"] != 0):
        raise ValueError("Volume de copie du champ incohérent")
    if backend == "kokkos" and (measured["input_bytes"] != 0 or measured["result_bytes"] <= 0):
        raise ValueError("Volume de récupération GPU incohérent")
    if measured["total_seconds"] < sum(measured[key] for key in ("prepare_seconds", "compute_seconds", "result_seconds")):
        raise ValueError("Chronomètres du bloc incohérents")
    values.update(workflow_seconds=wall, calls=calls, nodes=nodes, samples=samples,
                  execution_space=measured["execution_space"])
    return values, stats


def extrema_summary(records):
    groups = {}
    for row in records:
        groups.setdefault((row["case"], row["elements"], row["backend"]), []).append(row)
    return [{"case": case, "elements": size, "backend": backend,
             "metric": metric, "unit": "bytes" if metric.endswith("_bytes") else "s",
             **summarize(row[metric] for row in rows)}
            for (case, size, backend), rows in sorted(groups.items())
            for metric in ("prepare_seconds", "compute_seconds", "result_seconds",
                           "total_seconds", "input_bytes", "result_bytes", "workflow_seconds")]


def plot_extrema_comparison(summary, output, plt):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (metric, title) in zip(axes, (
        ("compute_seconds", "Calcul des extrema seul"),
        ("total_seconds", "Total du bloc : préparation + calcul + récupération"),
    )):
        for backend, label, color, style, marker in (
            ("cpu", "CPU hôte séquentiel", "#2878b5", "-", "o"),
            ("kokkos", "GPU — réduction Kokkos/CUDA", "#e58525", "--", "^"),
        ):
            rows = sorted((r for r in summary if r["backend"] == backend and r["metric"] == metric),
                          key=lambda r: r["elements"])
            ax.plot([r["elements"] for r in rows], [r["median"] for r in rows],
                    label=label, color=color, linestyle=style, marker=marker)
        ax.set(xlabel="Éléments par direction N", ylabel="Temps cumulé médian (s)", title=title)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, handlelength=4)
    fig.suptitle("Simulation GPU dans les deux cas — extrema CPU ou GPU aux mêmes pas")
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(output / "cpu_gpu_extrema.svg")
    plt.close(fig)


def write_extrema_html(output, summary, config):
    groups = {}
    for row in summary:
        groups.setdefault((row["elements"], row["backend"]), {})[row["metric"]] = row["median"]
    table = html_table(
        ("N", "Calcul des extrema", "Préparation (s)", "Calcul (s)", "Récupération (s)",
         "Total du bloc (s)", "Entrée copiée (octets)", "Résultat copié (octets)", "Workflow (s)"),
        ([size, backend, *[values[key] for key in (
            "prepare_seconds", "compute_seconds", "result_seconds", "total_seconds",
            "input_bytes", "result_bytes", "workflow_seconds")]]
         for (size, backend), values in sorted(groups.items())))
    text = (
        '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Extrema CPU/GPU</title>'
        '<style>body{font-family:sans-serif;margin:2rem}table{border-collapse:collapse}'
        'td,th{border:1px solid #aaa;padding:.5rem;text-align:right}</style>'
        '<h1>Extrema CPU hôte / GPU dans une simulation CUDA</h1>'
        f'<p>Médianes de {config["repetitions"]} essais, champs analysés tous les '
        f'{config["parameters"]["snap-time-interval"]} pas. Chaque temps est cumulé '
        'sur une exécution. Le bloc ne comprend ni le calcul physique ni le JSON.</p>'
        + table + '<p>cpu : parcours séquentiel après copie vers un tampon hôte ; '
        'kokkos : réduction CUDA et récupération de min/max et du drapeau de validité. '
        'Le maximum absolu est déduit des extrema. Les allocations sont hors du bloc.</p>'
        '<p>Le total est mesuré indépendamment : sa médiane ne se déduit pas en additionnant '
        'les médianes des composantes. Les octets indiquent les copies explicites cumulées, '
        'pas le trafic physique UVM/PCIe. Les mises à disposition peuvent inclure des migrations '
        'et de la synchronisation. Le workflow complet inclut aussi moyenne/variance et les écritures.</p>'
        '<p>Les résultats des extrema à chaque pas sont dans extrema.csv, sans seuil arbitraire. '
        'Des simulations indépendantes ne garantissent pas des champs bit à bit identiques ; '
        'une différence entre résultats ne suffit pas à incriminer la réduction.</p>'
        '<p>Figure : <a href="figures/cpu_gpu_extrema.svg">calcul et coût total</a>.</p></html>')
    (output / "cpu_gpu.html").write_text(text, encoding="utf-8")


def compare_cpu_gpu(config, cases, help_text):
    if "--extrema-backend" not in help_text:
        raise ValueError("Recompiler semproxy : --extrema-backend est absent")
    if "kokkos execution space: cuda" not in help_text.lower():
        raise ValueError("Expérience CPU/GPU : un exécutable CUDA et une machine GPU sont nécessaires")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    selected = get_sizes(config, cases)
    output, work = start_campaign("extrema-cpu-vs-gpu", config, 0)
    figures = output / "figures"
    env = json.loads((output / "environment.json").read_text(encoding="utf-8"))
    print(f"Comparaison des extrema : {len(selected) * 2 * config['repetitions']} simulations CUDA, aucun snapshot brut.", flush=True)
    if env["build"].get("CMAKE_BUILD_TYPE") != "Release":
        print("Compilation Release non confirmée par CMakeCache ; vérifier les options d'optimisation.", flush=True)
    records, extrema = [], []
    for case, n in selected:
        for repeat in range(1, config["repetitions"] + 1):
            pair = {}
            order = ("cpu", "kokkos") if repeat % 2 else ("kokkos", "cpu")
            for backend in order:
                directory = work / f"{case}-n{n}-run{repeat:02d}-{backend}"
                print(f"{case} N={n} essai {repeat} : extrema {backend}", flush=True)
                values, stats = run_extrema_case(config, n, backend, directory)
                records.append({"case": case, "elements": n, "repeat": repeat,
                                "backend": backend, **values})
                pair[backend] = stats["snapshots"]["per_snapshot"]
                for row in pair[backend]:
                    extrema.append({"case": case, "elements": n, "repeat": repeat,
                                    "backend": backend, "timestep_index": row["timestep_index"],
                                    "time_seconds": row["time_seconds"],
                                    **{key: row[key] for key in FIELDS[:3]}})
            if records[-1]["samples"] != records[-2]["samples"] or records[-1]["calls"] != records[-2]["calls"]:
                raise ValueError("Les deux chemins n'ont pas analysé les mêmes nombres de champs/pas")
            if [r["timestep_index"] for r in pair["cpu"]] != [r["timestep_index"] for r in pair["kokkos"]]:
                raise ValueError("Les instants analysés diffèrent")
            write_csv(output / "runs.csv", records)
            write_csv(output / "summary.csv", extrema_summary(records))
            write_csv(output / "extrema.csv", extrema)
            for backend in order:
                finish_trial(work / f"{case}-n{n}-run{repeat:02d}-{backend}", output)
    summary = extrema_summary(records)
    plot_extrema_comparison(summary, figures, plt)
    write_extrema_html(output, summary, config)
    finish_campaign(output, work, len(selected) * 2 * config["repetitions"])
    print(f"Résultats CPU/GPU : {output}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--cases",nargs="+",choices=("S","M","L"),help="Limiter aux tailles de référence")
    parser.add_argument("--data",nargs="+",choices=("snapshots","sismograms"),default=["snapshots","sismograms"])
    parser.add_argument("--compare-cpu-gpu", action="store_true",
                        help="Comparer les extrema CPU hôte / GPU avec config.json")
    args=parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = load_config(config_path, None if args.compare_cpu_gpu else "compare")
        if (args.cases and len(set(args.cases))!=len(args.cases)) or len(set(args.data))!=len(args.data):
            raise ValueError("Cas ou types de données répétés")
        # Old builds accept unknown flags, so reject them before a costly run.
        help_result = subprocess.run([config["executable"], "--help"],
                                     capture_output=True, text=True, check=True)
        if "--outputs" not in help_result.stdout:
            raise ValueError("Recompiler semproxy : l'exécutable ne propose pas --outputs")
        if args.compare_cpu_gpu:
            if args.data != ["snapshots", "sismograms"]:
                raise ValueError("--data est réservé à la comparaison ad-hoc/in-situ")
            compare_cpu_gpu(config, args.cases, help_result.stdout)
            return
        import numpy  # noqa: F401 — required by analyze.py
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        selected = get_sizes(config, args.cases)
        repetitions = config["repetitions"]
        k = config["parameters"]["snap-time-interval"]
        references = sum(case in CASES for case, _ in selected)
        precision_runs = references if "snapshots" in args.data else 0
        print(f"Tailles : {selected} ; types : {args.data} ; essais : {repetitions}")
        timed_runs = len(selected) * 2 * repetitions * len(args.data)
        print(f"Simulations prévues : {timed_runs} chronométrées et {precision_runs} pour la précision")
        _, _, volumes = estimate(config_path, args.cases, args.data)
        peak = max(row["peak_bytes"] for row in volumes)
        total = sum(row["snapshots_bytes"] + row["sismograms_bytes"] for row in volumes)
        print(f"Écritures binaires prévues {total/1e9:.3f} GB, pic temporaire {peak/1e9:.3f} GB.")
        backend = next((line.partition(":")[2].strip().lower() for line in help_result.stdout.splitlines()
                        if line.startswith("Kokkos execution space:")), "vector")
        output, work = start_campaign(f"ad-hoc-vs-in-situ-{backend}", config, peak)
        receivers = output / "receivers.txt"
        analyzer=Path(__file__).resolve().parents[1]/"analyze.py"
        records=[]; validation=[]; precision=[]; peak_inputs=[]
        sampling_validation = []
        for case,n in selected:
            for kind in args.data:
                ad_hoc_trials = []
                for repeat in range(1,repetitions+1):
                    pair={}
                    modes=("ad-hoc","in-situ") if repeat%2 else ("in-situ","ad-hoc")
                    for mode in modes:
                        directory=work/f"{case}-n{n}-{kind}-run{repeat:02d}-{mode}"
                        print(f"{case} N={n} {kind} essai {repeat}/{repetitions} : {mode}",flush=True)
                        values,stats,samples=execute(config,n,kind,mode,k,directory,receivers,analyzer)
                        if kind == "snapshots" and case in CASES and mode == "ad-hoc":
                            ad_hoc_trials.append((repeat, stats, samples))
                        records.append({"data":kind,"case":case,"elements":n,"mode":mode,"repeat":repeat,"samples":samples,"measurements":values})
                        pair[mode]=stats
                    validation.extend(compare_statistics(pair["ad-hoc"],pair["in-situ"],kind,case,n,repeat))
                    save_results(output,records,validation,precision)
                    for mode in modes:
                        finish_trial(work / f"{case}-n{n}-{kind}-run{repeat:02d}-{mode}", output)
                if kind == "snapshots" and case in CASES:
                    print(f"{case} N={n} : référence in-situ à chaque pas",flush=True)
                    reference = work / f"{case}-n{n}-precision-reference"
                    _,dense,dense_samples=execute(config,n,kind,"in-situ",1,reference,receivers,analyzer)
                    peak_inputs.append((dense, ad_hoc_trials[0][1], n, k))
                    for interval in sorted(config["precision_intervals"]):
                        row = precision_row(dense, case, n, interval, dense_samples)
                        precision.append(row)
                        if interval == k:
                            for repeat, stats, samples in ad_hoc_trials:
                                sampling_validation.append(sampling_validation_row(row, stats, repeat, samples))
                    write_csv(output / "sampling_validation.csv", sampling_validation)
                    save_results(output,records,validation,precision)
                    finish_trial(reference, output)
        summary=save_results(output,records,validation,precision)
        figures = output / "figures"
        plot_results(summary,figures,config,plt)
        for dense,sparse,n,k in peak_inputs:
            plot_peak(dense,sparse,n,k,figures,plt)
        if precision:
            plot_precision(precision, figures, plt)
        write_html(output,summary,validation,precision,config)
        finish_campaign(output, work, timed_runs)
        print(f"Campagne terminée. Tableaux : {output} ; figures : {figures}")
    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,ImportError,
            subprocess.SubprocessError) as error:
        parser.exit(1,f"Erreur : {error}\n")


if __name__=="__main__":
    main()
