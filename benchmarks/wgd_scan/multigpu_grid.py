"""Resumable multi-GPU driver for the conditional Poaceae two-event grids.

One worker process runs per device; CUDA_VISIBLE_DEVICES pins each worker
to a single GPU, so every CuPy call in the scanner stays on device 0 of its
process. Work units are single model settings (sigma retention, turnover
pair, assay, root prior). Workers claim units through per-unit advisory
locks, so a crashed or killed worker releases its unit and any rerun of the
same command computes only the units without a verified result file. Each
result is written to a temporary file, flushed and renamed. A merge orders
units by plan index, so the merged scientific record is identical for any
number of devices, any claim order and any resumption history.

    python multigpu_grid.py run --plan extended --inputs DIR --out DIR
    python multigpu_grid.py status --out DIR
    python multigpu_grid.py merge --out DIR

Use ``--devices cpu:8`` to emulate eight devices with NumPy workers.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_triplication_grid import (  # noqa: E402
    ASSAYS, BIRTH, DEATH, EXTENDED_RATES, EXTENDED_ROOT, EXTENDED_SIGMA, PANEL_SHA256,
    RETENTIONS, ROOT,
)

FORMAT = 1
BASE_SIGMA = (0., .005, .025, .075, .15, .30)
INPUT_NAMES = ("tree", "counts", "calibration", "bridge")


def log(message):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} {message}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    """Write, flush and rename so readers see either nothing or the whole file."""
    path = Path(path)
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"
    with open(pending, "w") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def make_units(plan, sigmas=None, rates=None, roots=None, assays=None, fp64_checks=0):
    """Ordered settings. Consecutive units share turnover and assay matrices."""
    if plan == "extended":
        sigmas, rates, roots, assays = EXTENDED_SIGMA, EXTENDED_RATES, EXTENDED_ROOT, ASSAYS
    elif plan == "base":
        sigmas = tuple(sigmas) if sigmas else BASE_SIGMA
        rates, roots, assays = tuple((b, d) for b in BIRTH for d in DEATH), ROOT, ("primary",)
    elif not (sigmas and rates and roots and assays):
        raise ValueError("A custom plan needs sigma, rate, root and assay values")
    units = [
        {"sigma": float(s), "birth": float(b), "death": float(d), "assay": a, "root": float(r),
         "precision": None}
        for s in sigmas for b, d in rates for a in assays for r in roots
    ]
    if fp64_checks:
        # Evenly spaced FP64 replicates of grid units, including both ends.
        picks = sorted({round(i * (len(units) - 1) / max(fp64_checks - 1, 1))
                        for i in range(fp64_checks)})
        units += [{**units[i], "precision": "float64", "checks": i} for i in picks]
    for index, unit in enumerate(units):
        unit["index"] = index
    return units


def plan_hash(definition):
    return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()


def unit_path(out, index):
    return out / "units" / f"unit_{index:05d}.json"


def load_result(out, index, digest):
    path = unit_path(out, index)
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if value.get("plan_sha256") != digest or value.get("index") != index:
        raise ValueError(f"{path} belongs to a different plan; use a fresh output directory")
    return value


def completed(out, definition, digest):
    return {i for i in range(len(definition["units"])) if unit_path(out, i).exists()
            and load_result(out, i, digest) is not None}


# --------------------------------------------------------------------------
# Worker


class Heartbeat(threading.Thread):
    """Emit a log line and a status file at a fixed period from a side thread."""

    def __init__(self, rank, period, status_path, state):
        super().__init__(daemon=True)
        self.rank, self.period, self.status_path, self.state = rank, period, status_path, state
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.wait(self.period):
            state = dict(self.state)
            unit = state.get("unit")
            running = time.time() - state["unit_started"] if unit is not None else 0.
            log(f"heartbeat rank={self.rank} device={state['device']} unit={unit} "
                f"batch={state['batch_done']}/{state['batch_total']} unit_s={running:.0f} "
                f"done_here={state['done']} skipped={state['skipped']}")
            try:
                atomic_json(self.status_path, {**state, "time": time.time()})
            except OSError:
                pass


def worker(args):
    out = args.out.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    definition, digest = manifest["definition"], manifest["plan_sha256"]
    units = definition["units"]
    if args.device == "cuda":
        import cupy as xp
        xp.cuda.Device(0).use()
        name = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        device = f"{name} [{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}]"
    else:
        xp = np
        device = f"CPU [{args.rank}]"
    state = {"rank": args.rank, "device": device, "unit": None, "unit_started": 0.,
             "batch_done": 0, "batch_total": 0, "done": 0, "skipped": 0}
    beat = Heartbeat(args.rank, args.heartbeat, out / "logs" / f"worker_{args.rank}.status.json", state)
    beat.start()

    from multi_event_wgd import (assay_matrices, focal_edges, load_counts, rate_matrices,
                                 root_prior, scan_pairs, setting_record)
    from wgd_edge_scan import read_tree

    inputs = out / "inputs"
    tree = read_tree(inputs / "tree")
    bridge = inputs / "bridge" if (inputs / "bridge").exists() else None
    values, groups = load_counts(inputs / "counts", tree.tip_names, bridge)
    calibration = json.loads((inputs / "calibration").read_text())["profiles"]
    focal = focal_edges(tree)
    sigma = focal["sigma"]
    retention = definition["retention"]
    states = definition["states"]
    log(f"worker rank={args.rank}/{args.world} device={device} families={len(values)} "
        f"units={len(units)} batch={args.batch} fused={args.fused}")

    # Contiguous starting blocks keep the matrix cache warm and spread
    # workers over the plan; locks resolve any overlap.
    group = max(1, definition["units_per_rate_block"])
    blocks = (len(units) + group - 1) // group
    first = (args.rank * blocks // args.world) * group
    order = [(first + i) % len(units) for i in range(len(units))]
    cache = {}
    processed = 0
    for index in order:
        if args.stop_after is not None and processed >= args.stop_after:
            log(f"worker rank={args.rank} stopping after {processed} units as requested")
            break
        if load_result(out, index, digest) is not None:
            continue
        lock_path = out / "units" / f"unit_{index:05d}.lock"
        with open(lock_path, "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                state["skipped"] += 1
                continue
            if load_result(out, index, digest) is not None:
                continue
            unit = units[index]
            precision = unit["precision"] or definition["precision"]
            key = (unit["sigma"], unit["birth"], unit["death"], unit["assay"])
            if key not in cache:
                cache.clear()
                base, alternatives = rate_matrices(
                    tree, states, unit["birth"], unit["death"], retention, focal,
                    fixed_sigma_retention=unit["sigma"])
                cache[key] = assay_matrices(tree, base, alternatives, unit["assay"], calibration)
            b, alt = cache[key]
            state.update(unit=index, unit_started=time.time(), batch_done=0, batch_total=0)

            def progress(done, total):
                state.update(batch_done=done, batch_total=total)

            started = time.perf_counter()
            names, null, single, double = scan_pairs(
                tree, values, root_prior(unit["root"], states), b, alt, xp=xp, batch=args.batch,
                dtype=precision, anchors=None, groups=groups, exclude=(sigma,),
                fused=args.fused and precision == "float32", progress=progress)
            if xp is not np:
                xp.cuda.Device(0).synchronize()
            wall = time.perf_counter() - started
            record = setting_record(names, null, single, double, focal, True, profiles=True)
            record["family_model_terms"] = len(values) * len(double) * len(retention) ** 2
            atomic_json(unit_path(out, index), {
                "format": FORMAT, "plan_sha256": digest, "index": index, "unit": unit,
                "result": json.loads(json.dumps(record)),
                "execution": {"device": device, "host": socket.gethostname(), "rank": args.rank,
                              "world": args.world, "batch": args.batch, "precision": precision,
                              "fused": bool(args.fused and precision == "float32"), "wall_s": wall,
                              "finished_unix": time.time()},
            })
            processed += 1
            state.update(unit=None, done=state["done"] + 1)
            log(f"unit {index} done rank={args.rank} sigma={unit['sigma']:g} birth={unit['birth']:.6g} "
                f"death={unit['death']:.6g} assay={unit['assay']} root={unit['root']:.4g} "
                f"precision={precision} rho_minus_core={record['rho_minus_core_given_sigma']:.3f} "
                f"best_pair={record['best_pair_edges']} wall_s={wall:.2f}")
    beat.stopped.set()
    beat.join()
    atomic_json(out / "logs" / f"worker_{args.rank}.status.json",
                {**state, "unit": None, "finished": True, "time": time.time()})
    log(f"worker rank={args.rank} finished: computed {state['done']} units")


# --------------------------------------------------------------------------
# Launcher


def resolve_devices(spec):
    kind, _, rest = spec.partition(":")
    if kind == "cpu":
        return "cpu", [str(i) for i in range(int(rest or 1))]
    if kind != "cuda":
        raise ValueError("Use cuda, cuda:0,1,... or cpu:N")
    if rest:
        return "cuda", rest.split(",")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return "cuda", [d for d in visible.split(",") if d.strip()]
    listing = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
    return "cuda", [str(i) for i, line in enumerate(listing.splitlines()) if line.startswith("GPU ")]


def prepare(args):
    """Create or verify the manifest and a private copy of the inputs."""
    out = args.out.resolve()
    (out / "units").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and args.inputs is None:
        return json.loads(manifest_path.read_text())
    if args.inputs is None:
        raise SystemExit("--inputs is required for a new output directory")
    work = args.inputs.resolve()
    sources = {
        "tree": work / "grass_dated_overlap.nwk",
        "counts": work / "grass_gene_tree_counts.tsv",
        "calibration": work / "calibration.json",
        "bridge": next((work / n for n in ("bridge.tsv", "family_bridge.tsv") if (work / n).is_file()), None),
    }
    missing = [k for k, v in sources.items() if v is None or not v.is_file()]
    if missing and not (missing == ["bridge"] and args.allow_no_bridge):
        raise SystemExit(f"Missing prepared inputs in {work}: {', '.join(missing)}")
    digests = {k: sha256(v) for k, v in sources.items() if v is not None}
    if args.plan != "custom" and not args.no_panel_check and digests["counts"] != PANEL_SHA256:
        raise SystemExit("The paper plans require the manuscript's verified Poaceae count matrix")
    retention = tuple(args.retention) if args.retention else RETENTIONS
    rates = [tuple(map(float, r.split(":"))) for r in args.rates] if args.rates else None
    units = make_units(args.plan, args.sigma, rates, args.root, args.assay, args.fp64_checks)
    per_block = len({(u["assay"], u["root"]) for u in units if u["precision"] is None})
    definition = {"format": FORMAT, "plan": args.plan, "retention": list(retention),
                  "states": args.states, "precision": args.precision, "inputs_sha256": digests,
                  "anchors": "all", "fixed_sigma": True, "units": units,
                  "units_per_rate_block": per_block}
    digest = plan_hash(definition)
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["plan_sha256"] != digest:
            raise SystemExit("This output directory holds a different plan or different inputs")
        return previous
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True)
    for name, source in sources.items():
        if source is not None:
            shutil.copyfile(source, inputs / name)
    manifest = {"plan_sha256": digest, "definition": definition, "created_unix": time.time()}
    atomic_json(manifest_path, manifest)
    return manifest


def run(args):
    manifest = prepare(args)
    out = args.out.resolve()
    definition, digest = manifest["definition"], manifest["plan_sha256"]
    total = len(definition["units"])
    kind, devices = resolve_devices(args.devices)
    done_at_start = completed(out, definition, digest)
    log(f"plan={definition['plan']} units={total} complete={len(done_at_start)} "
        f"devices={kind}:{','.join(devices)} batch={args.batch} out={out}")
    lock_file = open(out / ".launcher.lock", "a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another launcher is running on this output directory")

    telemetry = None
    if kind == "cuda" and shutil.which("nvidia-smi"):
        telemetry = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits", "-l", "30"],
            stdout=open(out / "logs" / "gpu_telemetry.csv", "a"), stderr=subprocess.STDOUT)

    def spawn(rank):
        env = dict(os.environ)
        if kind == "cuda":
            env["CUDA_VISIBLE_DEVICES"] = devices[rank]
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(args.cpu_threads)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "worker", "--out", str(out),
               "--rank", str(rank), "--world", str(len(devices)), "--device", kind,
               "--batch", str(args.batch), "--heartbeat", str(args.heartbeat)]
        if args.fused:
            cmd.append("--fused")
        if args.stop_after is not None:
            cmd += ["--stop-after", str(args.stop_after)]
        handle = open(out / "logs" / f"worker_{rank}.log", "a")
        return subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env, cwd=HERE)

    procs = {rank: spawn(rank) for rank in range(len(devices))}
    restarts = {rank: 0 for rank in procs}
    stopping = []

    def terminate(signum, _frame):
        stopping.append(signum)
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    started = time.time()
    last_report = 0.
    failed = False
    while True:
        alive = 0
        for rank, proc in list(procs.items()):
            code = proc.poll()
            if code is None:
                alive += 1
            elif code != 0 and not stopping and restarts[rank] < args.max_restarts:
                restarts[rank] += 1
                log(f"worker rank={rank} exited with {code}; restart {restarts[rank]}/{args.max_restarts}")
                procs[rank] = spawn(rank)
                alive += 1
            elif code != 0 and not getattr(proc, "reported", False):
                proc.reported = True
                failed = True
                log(f"worker rank={rank} exited with {code}; see logs/worker_{rank}.log")
        now = time.time()
        if now - last_report >= args.heartbeat or not alive:
            last_report = now
            done = len(completed(out, definition, digest))
            new = done - len(done_at_start)
            rate = new / max(now - started, 1e-9)
            eta = (total - done) / rate if rate > 0 else float("nan")
            current = []
            for rank in procs:
                try:
                    status = json.loads((out / "logs" / f"worker_{rank}.status.json").read_text())
                    current.append(f"{rank}:{status.get('unit')}@{status.get('batch_done')}/{status.get('batch_total')}")
                except (FileNotFoundError, json.JSONDecodeError):
                    current.append(f"{rank}:starting")
            log(f"progress {done}/{total} units, {new} this invocation, "
                f"{rate * 3600:.1f} units/h, eta_s={eta:.0f}, workers_alive={alive} [{' '.join(current)}]")
        if not alive:
            break
        time.sleep(min(2., args.heartbeat))
    if telemetry is not None:
        telemetry.terminate()
    done = completed(out, definition, digest)
    if len(done) == total:
        merged = merge(out)
        log(f"complete; merged {merged}")
        print(json.dumps(json.loads(merged.read_text())["summary"], indent=1), flush=True)
        return 0
    log(f"incomplete: {total - len(done)} units remain; rerun the same command to resume")
    return 1 if (failed or stopping) else 2


# --------------------------------------------------------------------------
# Merge and summary


def summarize(results, labels, focal):
    grid = [r for r in results if r["unit"]["precision"] is None]
    checks = [r for r in results if r["unit"]["precision"] is not None]

    def contrast_stats(rows):
        values = [r["result"]["rho_minus_core_given_sigma"] for r in rows]
        return {"settings": len(values), "min": min(values), "max": max(values),
                "rho_over_core": sum(v > 0 for v in values)}

    def profile(rows):
        # Profile each placement over every nuisance setting in rows:
        # max over settings and partner edges of the two-event likelihood.
        rho, core = focal["rho"], focal["core"]
        best_rho = max(s for r in rows for a, b, s in r["result"]["pair_best"]
                       if rho in (a, b) and core not in (a, b))
        best_core = max(s for r in rows for a, b, s in r["result"]["pair_best"]
                        if core in (a, b) and rho not in (a, b))
        return best_rho - best_core

    summary = {
        "settings_completed": len(grid),
        "family_model_terms": sum(r["result"]["family_model_terms"] for r in grid),
        "focal_edges": {k: [v, labels[str(v)]] for k, v in focal.items()},
        "rho_minus_core_given_sigma": contrast_stats(grid),
        "profiled_rho_minus_core_all_settings": profile(grid) if grid else None,
    }
    for field in ("assay", "sigma"):
        keys = sorted({r["unit"][field] for r in grid})
        summary[f"by_{field}"] = {
            str(key): {**contrast_stats([r for r in grid if r["unit"][field] == key]),
                       "profiled_rho_minus_core": profile([r for r in grid if r["unit"][field] == key])}
            for key in keys
        }
    pairs, singles = {}, {}
    for r in grid:
        pair = "|".join(labels[str(e)] for e in r["result"]["best_pair_edges"])
        pairs[pair] = pairs.get(pair, 0) + 1
        single = labels[str(r["result"]["best_single_edge"])]
        singles[single] = singles.get(single, 0) + 1
    summary["best_pair_counts"] = dict(sorted(pairs.items(), key=lambda x: -x[1]))
    summary["best_single_counts"] = dict(sorted(singles.items(), key=lambda x: -x[1]))
    gains = [r["result"]["best_pair_gain_over_single"] for r in grid]
    summary["best_pair_gain_over_single_range"] = [min(gains), max(gains)] if gains else None
    folds = [f for r in grid for f in r["result"]["anchored_leave_one_chromosome_out"]]
    summary["chromosome_holdouts"] = {
        "folds": len(folds),
        "rho_over_core": sum(f["test_rho_minus_core_given_sigma"] > 0 for f in folds),
        "pair_over_single": sum(f["test_pair_minus_single"] > 0 for f in folds),
    }
    if checks:
        rows = []
        for check in checks:
            reference = results[check["unit"]["checks"]]["result"]
            rows.append({
                "unit": check["unit"]["checks"],
                "abs_diff_rho_minus_core": abs(check["result"]["rho_minus_core_given_sigma"]
                                               - reference["rho_minus_core_given_sigma"]),
                "abs_diff_null": abs(check["result"]["null"] - reference["null"]),
                "same_best_pair": check["result"]["best_pair_edges"] == reference["best_pair_edges"],
                "same_best_single": check["result"]["best_single_edge"] == reference["best_single_edge"],
            })
        summary["fp64_checks"] = {
            "units": len(rows),
            "max_abs_diff_rho_minus_core": max(r["abs_diff_rho_minus_core"] for r in rows),
            "max_abs_diff_null": max(r["abs_diff_null"] for r in rows),
            "best_pair_agreement": sum(r["same_best_pair"] for r in rows),
            "best_single_agreement": sum(r["same_best_single"] for r in rows),
            "rows": rows,
        }
    return summary


def merge(out):
    out = Path(out).resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    definition, digest = manifest["definition"], manifest["plan_sha256"]
    results, execution = [], []
    for index in range(len(definition["units"])):
        value = load_result(out, index, digest)
        if value is None:
            raise SystemExit(f"Unit {index} is missing; run the plan to completion first")
        if value["unit"] != definition["units"][index]:
            raise SystemExit(f"Unit {index} does not match the plan")
        results.append({"unit": value["unit"], "result": value["result"]})
        execution.append({"index": index, **value["execution"]})
    from wgd_edge_scan import read_tree
    from multi_event_wgd import focal_edges
    tree = read_tree(out / "inputs" / "tree")
    labels = {str(i): name for i, name in enumerate(tree.label)}
    focal = focal_edges(tree)
    merged = {"plan_sha256": digest, "definition": definition, "edge_labels": labels,
              "focal_edges": focal, "summary": summarize(results, labels, focal), "units": results}
    target = out / "merged.json"
    atomic_json(target, merged)
    walls = [e["wall_s"] for e in execution]
    atomic_json(out / "execution.json", {
        "units": execution, "devices": sorted({e["device"] for e in execution}),
        "unit_wall_s_total": sum(walls), "unit_wall_s_median": float(np.median(walls)),
    })
    (out / "merged.sha256").write_text(f"{sha256(target)}  merged.json\n")
    return target


def status(out):
    out = Path(out).resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    definition, digest = manifest["definition"], manifest["plan_sha256"]
    done = completed(out, definition, digest)
    walls = [load_result(out, i, digest)["execution"]["wall_s"] for i in sorted(done)]
    contrast = [load_result(out, i, digest)["result"]["rho_minus_core_given_sigma"]
                for i in sorted(done) if definition["units"][i]["precision"] is None]
    print(json.dumps({
        "plan": definition["plan"], "units": len(definition["units"]), "complete": len(done),
        "missing": len(definition["units"]) - len(done),
        "median_unit_wall_s": float(np.median(walls)) if walls else None,
        "rho_minus_core_given_sigma_range": [min(contrast), max(contrast)] if contrast else None,
        "rho_over_core_settings": sum(v > 0 for v in contrast),
    }, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Launch one worker per device and merge when complete")
    r.add_argument("--plan", choices=["extended", "base", "custom"], default="extended")
    r.add_argument("--inputs", type=Path, help="Prepared inputs; needed only for a new output directory")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--devices", default="cuda", help="cuda (all visible), cuda:0,1,... or cpu:N")
    r.add_argument("--batch", type=int, default=4096)
    r.add_argument("--precision", choices=["float32", "float64"], default="float32")
    r.add_argument("--fused", action="store_true")
    r.add_argument("--fp64-checks", type=int, default=8,
                   help="Extra FP64 replicates of evenly spaced settings for the precision audit")
    r.add_argument("--heartbeat", type=float, default=60.)
    r.add_argument("--max-restarts", type=int, default=2)
    r.add_argument("--cpu-threads", type=int, default=2)
    r.add_argument("--allow-no-bridge", action="store_true")
    r.add_argument("--no-panel-check", action="store_true")
    r.add_argument("--stop-after", type=int, help=argparse.SUPPRESS)
    r.add_argument("--states", type=int, default=64)
    r.add_argument("--retention", type=float, nargs="+")
    r.add_argument("--sigma", type=float, nargs="+")
    r.add_argument("--rates", nargs="+", help="Custom plan birth:death pairs")
    r.add_argument("--root", type=float, nargs="+")
    r.add_argument("--assay", nargs="+", choices=ASSAYS)
    w = sub.add_parser("worker")
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--rank", type=int, required=True)
    w.add_argument("--world", type=int, required=True)
    w.add_argument("--device", choices=["cuda", "cpu"], required=True)
    w.add_argument("--batch", type=int, default=4096)
    w.add_argument("--fused", action="store_true")
    w.add_argument("--heartbeat", type=float, default=60.)
    w.add_argument("--stop-after", type=int)
    for name in ("status", "merge"):
        sub.add_parser(name).add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.batch < 1 or args.heartbeat <= 0 or args.heartbeat > 300:
            parser.error("Need a positive batch and a heartbeat of at most 300 s")
        return run(args)
    if args.command == "worker":
        try:
            worker(args)
        except Exception:
            traceback.print_exc()
            return 1
        return 0
    if args.command == "status":
        return status(args.out)
    print(merge(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
