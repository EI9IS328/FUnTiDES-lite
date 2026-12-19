"""Shared protocol for TP1/TP2/TP3. Estimation works before compilation."""
import csv
import getpass
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
from statistics import median, quantiles
import subprocess
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
RESERVE_BYTES = 1_000_000_000
CASES = ("S", "M", "L")


def load_config(path, experiment=None, *, check_executable=True):
    """Read config.json and, for a specific experiment, its sibling overrides."""
    path = Path(path).resolve()
    base = path.with_name("config.json") if experiment else path
    config = json.loads(base.read_text(encoding="utf-8"))
    required = {"executable", "receivers", "repetitions", "parameters", "sizes",
                "additional_sizes", "storage"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError(f"{base} doit contenir {', '.join(sorted(required))}")
    if type(config["repetitions"]) is not int or config["repetitions"] < 2:
        raise ValueError("Au moins deux répétitions sont nécessaires")
    sizes, extra = config["sizes"], config["additional_sizes"]
    if not isinstance(sizes, dict) or set(sizes) != set(CASES) or not isinstance(extra, list):
        raise ValueError("Tailles S, M, L et liste additional_sizes attendues")
    all_sizes = [*sizes.values(), *extra]
    if (any(type(n) is not int or n <= 0 for n in all_sizes) or
            len(set(all_sizes)) != len(all_sizes) or not sizes["S"] < sizes["M"] < sizes["L"]):
        raise ValueError("Tailles entières positives distinctes avec S < M < L")
    params = config["parameters"]
    if not isinstance(params, dict) or set(params) != {"order", "lx", "ly", "lz", "dt", "timemax", "snap-time-interval"}:
        raise ValueError("Paramètres requis : order, lx, ly, lz, dt, timemax, snap-time-interval")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in params.values()):
        raise ValueError("Les paramètres doivent être positifs et finis")
    if type(params["order"]) is not int or params["order"] not in (1, 2, 3):
        raise ValueError("order doit être 1, 2 ou 3")
    if type(params["snap-time-interval"]) is not int or params["timemax"] < params["dt"]:
        raise ValueError("Intervalle entier et au moins un pas de temps requis")
    storage = config["storage"]
    if not isinstance(storage, dict) or set(storage) != {"directory", "budget_gb"}:
        raise ValueError("storage doit contenir directory et budget_gb")
    budget = storage["budget_gb"]
    if type(budget) not in (int, float) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("budget_gb doit être positif et fini")
    if not isinstance(storage["directory"], str) or not storage["directory"].strip():
        raise ValueError("Répertoire de travail manquant")
    storage["directory"] = str((base.parent / storage["directory"]).absolute())
    for name in ("executable", "receivers"):
        target = (base.parent / config[name]).resolve()
        if (name == "receivers" or check_executable) and not target.is_file():
            raise ValueError(f"Fichier introuvable : {target}")
        config[name] = str(target)
    if check_executable and not os.access(config["executable"], os.X_OK):
        raise ValueError("semproxy n'est pas exécutable")
    if experiment:
        options = json.loads(path.read_text(encoding="utf-8"))
        keys = {"compare": {"precision_intervals"}, "strong": {"size", "threads"}, "weak": {"cases"}}
        required_options = keys[experiment]
        scaling_options = {"protocol", "timemax", "repetitions", "cpu_ids"}
        scaling = experiment in ("strong", "weak") and isinstance(options, dict) and "protocol" in options
        if scaling:
            required_options = required_options | scaling_options
        if not isinstance(options, dict) or set(options) != required_options:
            raise ValueError(f"Champs attendus dans {path} : {', '.join(sorted(required_options))}")
        if scaling:
            if options["protocol"] not in ("compute", "workflow"):
                raise ValueError("Le protocole de scaling doit être compute ou workflow")
            duration = options.pop("timemax")
            if type(duration) not in (int, float) or not math.isfinite(duration) or duration < params["dt"]:
                raise ValueError("timemax doit être fini et au moins égal à dt")
            params["timemax"] = duration
            if type(options["repetitions"]) is not int or options["repetitions"] < 5:
                raise ValueError("Le scaling demande au moins cinq répétitions")
            cpus = options["cpu_ids"]
            if (not isinstance(cpus, list) or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
                    or len(cpus) != len(set(cpus))):
                raise ValueError("cpu_ids doit être une liste d'identifiants CPU distincts et positifs ou nuls")
        if experiment == "compare":
            intervals = options["precision_intervals"]
            if (not isinstance(intervals, list) or any(type(k) is not int or k <= 0 for k in intervals)
                    or len(set(intervals)) != len(intervals) or 1 not in intervals
                    or params["snap-time-interval"] not in intervals):
                raise ValueError("Intervalles positifs distincts incluant 1 et snap-time-interval")
        elif experiment == "strong":
            threads = options["threads"]
            if (type(options["size"]) is not int or options["size"] <= 0 or
                    not isinstance(threads, list) or len(threads) < 2 or
                    any(type(p) is not int or p <= 0 for p in threads) or
                    threads != sorted(set(threads)) or threads[0] != 1):
                raise ValueError("Taille positive et au moins deux nombres de threads croissants à partir de 1")
        else:
            cases = options["cases"]
            if not isinstance(cases, list) or len(cases) < 2:
                raise ValueError("Au moins deux cas de weak scaling sont nécessaires")
            previous = 0
            for case in cases:
                if (not isinstance(case, dict) or set(case) != {"threads", "ex", "ey", "ez"} or
                        any(type(v) is not int or v <= 0 for v in case.values())):
                    raise ValueError("Chaque cas exige threads, ex, ey, ez entiers positifs")
                p = case["threads"]
                if p <= previous or (not previous and p != 1):
                    raise ValueError("Threads croissants à partir de 1")
                elements = case["ex"] * case["ey"] * case["ez"]
                if p == 1:
                    base_elements = elements
                if elements != p * base_elements:
                    raise ValueError("Le nombre d'éléments par thread doit rester constant")
                previous = p
        config.update(options)
    return config


def get_sizes(config, cases=None):
    """Explicit --cases selects references only. Otherwise include the full sweep."""
    sizes = {n: case for case, n in config["sizes"].items()}
    if cases is None:
        sizes.update({n: f"N{n}" for n in config["additional_sizes"]})
    return [(label, n) for n, label in sorted(sizes.items()) if cases is None or label in cases]


def summarize(values):
    """Inclusive quartiles use linear interpolation at (n - 1) * probability."""
    values = list(values)
    q1, _, q3 = quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {"median": median(values), "min": min(values), "max": max(values),
            "q1": q1, "q3": q3, "repetitions": len(values)}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_csv(path, rows):
    """Keep the last complete CSV visible until its replacement is ready."""
    if not rows:
        raise ValueError(f"Sauvegarde vide refusée : {path}")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        write_csv(pending, rows)
        pending.replace(path)


def run_command(command, directory, name, env=None):
    log_path = directory / f"{name}.log"
    with log_path.open("w", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        try:
            subprocess.run(command, cwd=directory, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Échec de {name}, consulter {log_path}") from error


def cpu_core(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return tuple((topology / key).read_text().strip() for key in ("physical_package_id", "core_id"))


def cpu_resources():
    """Count physical cores within the process affinity mask when Linux exposes them."""
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    cores = set()
    try:
        for cpu in cpus:
            cores.add(cpu_core(cpu))
    except OSError:
        cores = set()
    model = None
    try:
        model = next((line.split(":", 1)[1].strip()
                      for line in Path("/proc/cpuinfo").read_text().splitlines()
                      if line.startswith("model name")), None)
    except OSError:
        pass
    return {"affinity_cpus": cpus, "physical_cores": len(cores) or None, "cpu_model": model}


def probe(*args):
    try:
        result = subprocess.run(args, cwd=PROJECT_ROOT, capture_output=True,
                                text=True, timeout=10, check=True)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment(config, work):
    import matplotlib
    import numpy

    executable = config["executable"]
    build = {}
    cache = Path(executable).parent.parent / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            key = line.split(":", 1)[0]
            if key in {"CMAKE_BUILD_TYPE", "USE_KOKKOS", "USE_VECTOR", "ENABLE_CUDA",
                       "Kokkos_ENABLE_OPENMP", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS",
                       "CMAKE_CXX_FLAGS_RELEASE", "Kokkos_ENABLE_CUDA"} and "=" in line:
                build[key] = line.split("=", 1)[1]
    compiler = build.get("CMAKE_CXX_COMPILER")
    help_text = probe(executable, "--help") or ""
    backend = next((s.split(": ", 1)[1] for s in help_text.splitlines()
                    if s.startswith("Kokkos execution space: ")), None)
    if not backend and build.get("USE_VECTOR") == "ON":
        backend = "Vector"
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        ram = None
    return {
        **cpu_resources(), "machine": platform.node(), "system": platform.platform(),
        "ram_bytes": ram, "available_threads": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "gpu": probe("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "build": build, "execution_space": backend,
        "compiler_version": probe(compiler, "--version") if compiler else None,
        "python": sys.version, "numpy": numpy.__version__, "matplotlib": matplotlib.__version__,
        "git_commit": probe("git", "rev-parse", "HEAD"),
        "work_directory": str(work),
        "filesystem": probe("findmnt", "-n", "-o", "FSTYPE,SOURCE,TARGET", "-T", str(work)),
        "cache_policy": "Écritures jusqu'à close() sans fsync. Relecture immédiate sans purge du cache.",
        "timing": "Temps mural des processus avec perf_counter. Validation et synthèse hors chronométrage.",
        "quartiles": "Interpolation linéaire au rang (n - 1) × p à partir de zéro.",
    }


def storage_root(config):
    base = Path(config["storage"]["directory"])
    if not base.is_dir():
        raise ValueError(f"Stockage indisponible : {base}. Vérifier storage.directory dans config.json")
    user = getpass.getuser()
    if user in ("", ".", "..") or Path(user).name != user:
        raise ValueError("Nom d'utilisateur invalide pour le stockage de travail")
    root = base / user / "funtides"
    root.mkdir(parents=True, exist_ok=True)
    if not os.access(root, os.W_OK | os.X_OK):
        raise ValueError(f"Stockage non accessible en écriture : {root}")
    return root


def check_storage(config, raw_bytes):
    """Check the configured work volume, including retained renders and failed trials."""
    budget = config["storage"]["budget_gb"] * 1e9
    required = raw_bytes + RESERVE_BYTES
    if required > budget:
        raise ValueError(f"Pic brut de {raw_bytes/1e9:.3f} GB + 1 GB de réserve au-delà du budget "
                         f"de {budget/1e9:g} GB. Réduire les tailles ou revoir les intervalles.")
    root = storage_root(config)
    occupied = sum(p.stat().st_size for p in root.rglob("*") if not p.is_symlink() and p.is_file())
    if occupied + required > budget or shutil.disk_usage(root).free < required:
        raise ValueError(f"Stockage insuffisant dans {root} pour {required/1e9:.3f} GB réserve incluse "
                         f"({occupied/1e9:.3f} GB déjà présents, budget de {budget/1e9:g} GB)")
    return root


def start_campaign(name, config, peak_bytes, info=None, *, resume=False):
    """Keep earlier campaigns intact, including those already tracked by Git."""
    root = check_storage(config, peak_bytes)
    # The suite selects the same unique basename for reports and figures.
    # Never silently change that name: the CFL study needs this exact TP1 run.
    campaign = os.environ.get("FUNTIDES_CAMPAIGN")
    if campaign is not None:
        if not campaign or campaign in (".", "..") or Path(campaign).name != campaign:
            raise ValueError("Nom de campagne invalide")
        output = RESULTS_DIR / campaign
    else:
        output = RESULTS_DIR / name
        index = 1
        while output.exists() or output.is_symlink():
            index += 1
            output = RESULTS_DIR / f"{name}-{index}"
    if resume:
        if not campaign or output.is_symlink() or not output.is_dir():
            raise ValueError("Reprise impossible sans dossier de campagne valide")
        for filename in ("config.json", "environment.json", "receivers.txt", "figures"):
            if (output / filename).is_symlink():
                raise ValueError(f"Lien symbolique refusé : {output / filename}")
        previous = json.loads((output / "environment.json").read_text(encoding="utf-8"))
        saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
        if saved != config or (output / "receivers.txt").read_bytes() != Path(config["receivers"]).read_bytes():
            raise ValueError("Configuration ou récepteurs modifiés. Reprise refusée.")
        keys = ("machine", "cpu_model", "affinity_cpus", "build", "compiler_version",
                "execution_space", "git_commit", "simulation_environment", "analysis_environment",
                "python", "numpy", "filesystem", "cache_policy", "timing", "scaling_sha256")
        changed = [k for k in keys if k not in previous or previous[k] != info[k]]
        if not info["git_commit"] or not info["machine"]:
            raise ValueError("Machine ou version Git inconnue. Reprise refusée.")
        if changed:
            raise ValueError(f"Reprise incompatible ({', '.join(changed)}). "
                             "Résultats conservés. Lancer sans --resume pour une nouvelle série.")
        # Leave unfinished binaries and logs intact, even if a child process survived.
        print(f"Ancien espace de travail laissé intact : {previous['work_directory']}", flush=True)
    else:
        output.mkdir(parents=True)
    (output / "figures").mkdir(exist_ok=resume)
    work = Path(tempfile.mkdtemp(prefix=output.name + "-", dir=root))
    info = environment(config, work) if info is None else dict(info, work_directory=str(work))
    if resume:
        info["previous_work_directories"] = [*previous.get("previous_work_directories", []),
                                             previous["work_directory"]]
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            path = Path(tmp) / "environment.json"
            path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            path.replace(output / path.name)
    else:
        shutil.copyfile(config["receivers"], output / "receivers.txt")
        for filename, data in (("config.json", config), ("environment.json", info)):
            (output / filename).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Mesures dans {output}\nDonnées de travail dans {work}", flush=True)
    return output, work


def finish_trial(directory, output, *, render_steps=(), render_kind="both", peak_pressure=False):
    """Keep the original measurements. Only discard files from a validated trial."""
    folder = directory / "snapshots"
    figures = directory / "figures"
    if any(path.is_symlink() for path in (directory, folder, figures)):
        raise ValueError(f"Nettoyage refusé, lien symbolique dans {directory}")
    if render_kind not in ("both", "snapshots", "slices"):
        raise ValueError(f"Type de rendu inconnu : {render_kind}")
    prefix = "slice" if render_kind == "slices" else "snapshot"
    renders = [figures / f"{prefix}_{step}.svg" for step in render_steps]
    if renders and render_kind == "both":
        renders.append(directory / "sismos.svg")
    for path in renders:
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Rendu absent ou invalide : {path}")
    target = output / directory.name
    target.mkdir()
    reports = []
    for path in directory.iterdir():
        if path.suffix == ".json" and path.is_file() and not path.is_symlink():
            shutil.copyfile(path, target / path.name)
            reports.append(path)
    if not (target / "metrics.json").is_file():
        raise ValueError(f"Rapport de mesure manquant pour {directory}")
    if render_kind == "slices":
        files = [folder / "slice_mesh.bin", directory / "slices.log"]
        files.extend(folder / f"slice_{step}.bin" for step in render_steps)
    else:
        files = [directory / "sismos.bin", folder / "mesh.bin"]
        if peak_pressure:
            files.append(folder / "peak_pressure.bin")
        files.extend(p for p in folder.glob("snapshot_*.bin") if p.stem.removeprefix("snapshot_").isdigit())
    files.extend(directory / f"{name}.log" for name in
                 ("simulation", "analysis", "snapshots", "sismos", "propagation"))
    for path in files + reports + renders:
        if path.is_file() and not path.is_symlink():
            path.unlink()
    for path in (folder, figures, directory):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def finish_campaign(output, work, expected_runs):
    """Let the next campaign start only after reports and cleanup are complete."""
    with (output / "runs.csv").open(newline="", encoding="utf-8") as source:
        count = sum(1 for _ in csv.DictReader(source))
    if count != expected_runs:
        raise ValueError(f"{output} : {count} essais enregistrés sur {expected_runs} attendus")
    figures = list((output / "figures").glob("*.svg"))
    if not figures or any(not p.stat().st_size for p in [output / "summary.csv", *figures]):
        raise ValueError(f"Synthèse ou figures incomplètes dans {output}")
    # rmdir never removes an unexpected file or a previous campaign.
    work.rmdir()
    print(f"{count} essais chronométrés sauvegardés. Espace de travail libéré.", flush=True)
