"""Run resumable conditional triplication sensitivity scans on one CUDA GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

RETENTIONS = (.005, .01, .02, .035, .05, .075, .10, .15, .20, .30, .40, .50, .65, .80)
BIRTH = (.0025, .0033335100774469903, .0044)
DEATH = (.0075, .012)
ROOT = (.035, .065, .15, .3934693402873666)
EXTENDED_SIGMA = (0., .005, .025, .075, .15, .30, .45)
EXTENDED_RATES = (
    (.0033335100774469903, .009435645663908337),
    (.0025, .0075),
    (.0033335100774469903, .012),
    (.0044, .009435645663908337),
)
EXTENDED_ROOT = (.035, .065, .15, .25, .3934693402873666, .60)
ASSAYS = ("primary", "permissive", "strict", "complete")
PANEL_SHA256 = "4a6e775725bd7c58d056da1fc2b080a02058304fd82a8099a13ef519b528c320"
PANEL_FAMILIES = 16265
CONDITIONAL_EDGE_PAIRS = 1081


@dataclass(frozen=True)
class Shard:
    sigma: float
    birth: tuple
    death: tuple
    root: tuple
    assays: tuple
    suffix: str = ""

    @property
    def filename(self):
        return f"g4_fixed_triplication_{self.sigma:g}{self.suffix}.json"

    @property
    def settings(self):
        return len(self.birth) * len(self.death) * len(self.root) * len(self.assays)


def make_plan(sigmas, extended):
    if extended:
        return [
            Shard(sigma, (birth,), (death,), EXTENDED_ROOT, ASSAYS, f"_rates_{i}")
            for sigma in sigmas
            for i, (birth, death) in enumerate(EXTENDED_RATES)
        ]
    return [Shard(sigma, BIRTH, DEATH, ROOT, ("primary",)) for sigma in sigmas]


def execute(shard, common, work, output):
    target = output / shard.filename
    if target.exists():
        checkpoint = json.loads(target.read_text())
        if len(checkpoint["grid"]) == shard.settings:
            saved = {(g["birth"], g["death"], g["root"], g["assay"]) for g in checkpoint["grid"]}
            expected = {
                (b, d, r, a) for b in shard.birth for d in shard.death
                for r in shard.root for a in shard.assays
            }
            if saved != expected or checkpoint.get("fixed_sigma_retention") != shard.sigma:
                raise ValueError(f"Completed checkpoint does not match the plan: {target}")
            print(f"Verified complete {target.name}", flush=True)
            return
    cmd = common + ["--fixed-sigma-retention", str(shard.sigma), "--out", str(target),
                    "--birth", *map(str, shard.birth), "--death", *map(str, shard.death),
                    "--root", *map(str, shard.root), "--assay", *shard.assays]
    print(f"{target.name}: {shard.settings} planned settings", flush=True)
    subprocess.run(cmd, cwd=work, check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "2"})


def summarize(plan, output):
    completed = 0
    scores = 0
    contrast = []
    for shard in plan:
        target = output / shard.filename
        if not target.exists():
            continue
        checkpoint = json.loads(target.read_text())
        completed += len(checkpoint["grid"])
        scores += checkpoint["pair_family_grid_scores_completed"]
        contrast.extend(float(r["rho_minus_core_given_sigma"]) for r in checkpoint["grid"])
    return {
        "settings_completed": completed,
        "settings_planned": sum(shard.settings for shard in plan),
        "family_model_terms_completed": scores,
        "rho_minus_core_given_sigma_range": [min(contrast), max(contrast)] if contrast else None,
        "rho_over_core_settings": sum(value > 0 for value in contrast),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sigma", nargs="*", type=float)
    parser.add_argument("--extended", action="store_true", help="Full 672-setting Poaceae sensitivity design")
    parser.add_argument("--work", type=Path, default=Path.cwd(), help="Prepared inputs")
    parser.add_argument("--output", type=Path, help="Checkpoint directory, preferably persistent")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--jobs", type=int, help="Concurrent scanner processes on the same GPU")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--scanner", type=Path, default=Path(__file__).with_name("multi_event_wgd.py"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true", help="Read existing checkpoints without accessing the GPU")
    args = parser.parse_args()
    sigmas = tuple(args.sigma) or (EXTENDED_SIGMA if args.extended else ())
    if not sigmas or len(set(sigmas)) != len(sigmas) or any(not 0 <= s < 1 for s in sigmas):
        parser.error("Specify distinct retention values in [0,1), or use --extended")
    jobs = args.jobs if args.jobs is not None else (3 if args.extended else 1)
    if jobs < 1 or args.batch < 1:
        parser.error("Require positive process count and batch size")
    plan = make_plan(sigmas, args.extended)
    work = args.work.resolve()
    output = args.output.resolve() if args.output else work
    if args.dry_run:
        settings = sum(s.settings for s in plan)
        print(json.dumps({
            "shards": len(plan), "settings": settings, "jobs": jobs,
            "expected_family_model_terms_on_poaceae":
                settings * PANEL_FAMILIES * CONDITIONAL_EDGE_PAIRS * len(RETENTIONS)**2,
        }, indent=2))
        return
    if args.status:
        print(json.dumps(summarize(plan, output), indent=2))
        return

    counts_path = work / "grass_gene_tree_counts.tsv"
    bridge = "bridge.tsv" if (work / "bridge.tsv").is_file() else "family_bridge.tsv"
    required = (counts_path, work / "grass_dated_overlap.nwk", work / "calibration.json", work / bridge)
    if not all(p.is_file() for p in required):
        parser.error("The input directory must contain the Poaceae counts, tree, calibration and family bridge")
    if args.extended and hashlib.sha256(counts_path.read_bytes()).hexdigest() != PANEL_SHA256:
        parser.error("The extended design requires the manuscript's verified Poaceae archive matrix")

    output.mkdir(parents=True, exist_ok=True)
    common = [sys.executable, "-u", str(args.scanner.resolve()),
              "--tree", "grass_dated_overlap.nwk", "--counts", counts_path.name,
              "--bridge", bridge, "--calibration", "calibration.json", "--device", "cuda",
              "--precision", "float32", "--batch", str(args.batch), "--resume",
              "--retention", *map(str, RETENTIONS)]
    if args.fused:
        common.append("--fused")

    name = "extended" if args.extended else "base"
    with (output / f".g4_{name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This checkpoint directory already has a worker for the selected plan")
        with (output / f"g4_{name}_gpu.csv").open("a") as telemetry:
            monitor = subprocess.Popen([
                "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total",
                "--format=csv,noheader,nounits", "-l", "1",
            ], stdout=telemetry, stderr=subprocess.STDOUT)
            started = perf_counter()
            try:
                if args.extended:
                    first = plan[0]
                    probe = Shard(first.sigma, first.birth, first.death, (first.root[0],),
                                  (first.assays[0],), "_probe")
                    execute(probe, common, work, output)
                with ThreadPoolExecutor(max_workers=jobs) as pool:
                    list(pool.map(lambda shard: execute(shard, common, work, output), plan))
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
                    monitor.wait(timeout=10)
        summary = summarize(plan, output)
        summary["job_wall_seconds_this_invocation"] = perf_counter() - started
        target = output / f"g4_{name}_summary.json"
        pending = target.with_suffix(".tmp")
        pending.write_text(json.dumps(summary, indent=2) + "\n")
        pending.replace(target)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
