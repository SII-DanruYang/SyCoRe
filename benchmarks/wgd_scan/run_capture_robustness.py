"""Checkpoint a prespecified sensitivity grid for whole-tree WGD declarations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

DETECTION = (.40, .65, .85, .95)
CORRELATION = (0., .29, .55)
FAMILIES = (512, 2048, 8192)
REFERENCE = 511
EVALUATION = 512


@dataclass(frozen=True)
class Case:
    families: int
    detection: float
    correlation: float
    seed: int

    def name(self):
        return f"n{self.families}_p{self.detection:.2f}_r{self.correlation:.2f}"

    def file(self, output):
        return output / f"{self.name()}.json"

    def load_result(self, output):
        path = self.file(output)
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        observed = (d["families_per_replicate"], d["detection"], d["correlation"], d["seed"])
        expected = (self.families, self.detection, self.correlation, self.seed)
        if (
            observed != expected or len(d["nuisance_grid"]) != 7
            or d["calibration_replicates_per_reference"] != REFERENCE
            or d["test_replicates_per_truth"] != EVALUATION
        ):
            raise ValueError(f"Checkpoint experiment changed: {path}")
        return d


def execute(case, output):
    if case.load_result(output) is not None:
        return
    print(f"Starting {case.name()}", flush=True)
    script = Path(__file__).with_name("null_calibration.py")
    with (output / f"{case.name()}.log").open("a") as log:
        subprocess.run(
            [sys.executable, "-u", str(script), "--profile-rates",
             "--out", str(case.file(output)), "--families", str(case.families),
             "--detection", str(case.detection), "--correlation", str(case.correlation),
             "--seed", str(case.seed), "--calibration-replicates", str(REFERENCE),
             "--test-replicates", str(EVALUATION)],
            check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            stdout=log, stderr=subprocess.STDOUT,
        )


def summary(cases, output):
    runs = [d for c in cases if (d := c.load_result(output)) is not None]
    panels = 2 * REFERENCE + 3 * EVALUATION
    return {
        "cases_completed": len(runs),
        "cases_planned": len(cases),
        "independent_simulated_panels_completed": panels * len(runs),
        "accepted_simulated_families_completed": panels * sum(d["families_per_replicate"] for d in runs),
        "cases": [
            {name: d[name] for name in
             ("families_per_replicate", "detection", "correlation", "seed", "results", "wall_s")}
            for d in runs
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("workers must be positive")
    cases = [Case(f, p, r, 748200 + i)
             for i, (f, p, r) in enumerate(product(FAMILIES, DETECTION, CORRELATION))]
    out = args.out.resolve()
    if args.status:
        print(json.dumps(summary(cases, out), indent=2))
        return

    out.mkdir(parents=True, exist_ok=True)
    errors = []
    with (out / ".calibration.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A worker already manages this checkpoint directory")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(execute, c, out): c for c in cases}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    future.result()
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    errors.append(case.name())
                    print(f"Failed {case.name()}: {exc}", flush=True)
                else:
                    checkpoint = summary(cases, out)
                    pending = out / "summary.tmp"
                    pending.write_text(json.dumps(checkpoint, indent=2, allow_nan=False) + "\n")
                    pending.replace(out / "summary.json")
                    print(f"Saved {case.name()} ({checkpoint['cases_completed']}/{len(cases)})", flush=True)
    if errors:
        parser.exit(1, "Incomplete cases: " + ", ".join(errors) + "\n")


if __name__ == "__main__":
    main()
