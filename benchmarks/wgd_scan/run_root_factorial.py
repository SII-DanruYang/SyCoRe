import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=Path, required=True)
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--fold", type=int, action="append", choices=range(5))
parser.add_argument("--task", help="Run a single named cell")
args = parser.parse_args()
archive = args.repo / "results/wgd_scan/r7-joint-root"
legacy = args.repo / "results/wgd_scan/r5-section6/fold0-root-joint"
script = args.repo / "benchmarks/wgd_scan/profile_grass_wgd.py"
args.out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
candidates = ("null", "rho", "core", "deep")
tasks = [(states, bound, fold, candidate)
         for fold, candidate, (states, bound) in product(
             range(5), candidates, ((96, "0.01"), (64, "0.01"), (96, "0.03"), (64, "0.03")))
         if not (states == 64 and bound == "0.03" and fold > 0)]

def label(task):
    states, bound, fold, candidate = task
    return f"s{states}-p{bound[-2:]}-fold{fold}-{candidate}"

def run(task):
    states, bound, fold, candidate = task
    name = label(task)
    done = args.out / f"{name}.json"
    array = args.out / f"{name}.npy"
    if done.is_file() and array.is_file():
        if json.loads(done.read_text()).get("optimizer_success"):
            return True
    initial = (legacy / f"core_marker_{candidate}_f0_root_s64_p03.json" if fold == 0
               else archive / f"init/fold{fold}-{candidate}.json")
    with TemporaryDirectory(prefix=f".{name}-", dir=args.out) as tmp:
        prefix = Path(tmp) / name
        command = [sys.executable, str(script), "--tree",
                   str(args.inputs / "grass_dated_overlap.nwk"), "--counts",
                   str(args.inputs / "grass_gene_tree_counts.tsv"), "--markers",
                   str(args.inputs / "markers.json"), "--regime", "core",
                   "--candidate", candidate, "--fold", str(fold), "--seed", "731",
                   "--states", str(states), "--root-p-min", bound, "--fit-root",
                   "--optimizer", "Powell", "--maxiter", "32", "--init",
                   str(initial), "--out", str(prefix)]
        print("START", name, flush=True)
        log_path = args.out / f"{name}.log"
        with log_path.open("a") as log:
            code = subprocess.run(command, env=env, cwd=args.repo,
                                  stdout=log, stderr=subprocess.STDOUT).returncode
        if code or not prefix.with_suffix(".json").is_file():
            print("FAIL", name, code, flush=True)
            return False
        receipt = json.loads(prefix.with_suffix(".json").read_text())
        receipt.update(root_p_min=float(bound), start_file=str(initial.relative_to(args.repo)),
                       optimizer="Powell", maxiter=32)
        prefix.with_suffix(".json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        prefix.with_suffix(".npy").replace(array)
        prefix.with_suffix(".json").replace(done)
        success = receipt["optimizer_success"]
        print("DONE" if success else "LIMIT", name, round(receipt["wall_s"], 1), flush=True)
        return success

if args.fold is not None:
    tasks = [task for task in tasks if task[2] in args.fold]
if args.task:
    tasks = [task for task in tasks if label(task) == args.task]
    if not tasks:
        parser.error("unknown task")
with ThreadPoolExecutor(max_workers=args.workers) as pool:
    verdicts = list(pool.map(run, tasks))
if not all(verdicts):
    raise SystemExit(1)
