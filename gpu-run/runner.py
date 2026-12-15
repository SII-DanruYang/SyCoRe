import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from compare import compare
from env import experiment_env


PACKAGE_DATA = Path(__file__).resolve().parent / "data"
CHROMOSOME_WORKBOOK = "41467_2026_76979_MOESM4_ESM.xlsx"


def input_path(data, name):
    source = (data / name).resolve()
    if not source.is_relative_to(data.resolve()):
        raise ValueError(f"Invalid input path {name!r}")
    if name == CHROMOSOME_WORKBOOK and not source.exists():
        return PACKAGE_DATA / name
    return source


def checked_inputs(mode, data):
    manifest = PACKAGE_DATA / "MANIFEST.tsv"
    if not manifest.is_file():
        raise ValueError("Package input manifest data/MANIFEST.tsv is missing")
    with manifest.open(newline="") as handle:
        entries = list(csv.DictReader(handle, delimiter="\t"))
    if not entries:
        raise ValueError("Package input manifest has no entries")
    for entry in entries:
        if mode == "quick" and entry["mode"] == "full":
            continue
        if entry["mode"] not in {"quick", "full", "both"}:
            raise ValueError(f"Invalid mode for {entry['file']!r}")
        if mode == "full" and entry["mode"] == "quick":
            continue
        source = input_path(data, entry["file"])
        if not source.is_file() or source.stat().st_size != int(entry["bytes"]):
            raise ValueError(
                f"Missing or wrong-size input {source}. "
                f"Restore it from gpu-run/data/ in the same revision "
                "using authorized access, then supply --data-dir."
            )
        with source.open("rb") as handle:
            sha = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {source}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def verify_holdout(actual, expected):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError("Unexpected chromosome holdout fields")
        for key, value in expected.items():
            verify_holdout(actual[key], value)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError("Unexpected chromosome holdout rows")
        for entry, reference in zip(actual, expected):
            verify_holdout(entry, reference)
    elif isinstance(expected, float):
        if type(actual) is not float or not math.isclose(actual, expected, abs_tol=1e-14, rel_tol=0):
            raise ValueError(f"Chromosome statistic differs from frozen result {expected}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Chromosome metadata differs from frozen result {expected!r}")


def main():
    mode, data_arg, out_arg = sys.argv[1:]
    if mode not in {"quick", "full"}:
        raise ValueError(f"Invalid mode {mode!r}")
    out = Path(out_arg)
    start = time.monotonic()
    receipt = {"mode": mode, "status": "FAIL", "checks": []}
    chromosome_result = out / "chromosome-holdout.json"
    staging = chromosome_result.with_suffix(".tmp")
    chromosome_result.unlink(missing_ok=True)
    staging.unlink(missing_ok=True)
    try:
        receipt["manifest_sha256"] = checked_inputs(mode, Path(data_arg))
        experiment = Path(__file__).with_name("experiment.py")
        cuda = os.environ.get("BIOGPU_CUDA") == "1"
        receipt["requested_compute_device"] = "cuda" if cuda else "cpu"
        env = experiment_env(experiment.parent, out, cuda=cuda)
        result = out / "results.json"
        result.unlink(missing_ok=True)
        finished = subprocess.run(
            [sys.executable, str(experiment), mode, data_arg, out_arg],
            timeout=900 if mode == "quick" else None,
            check=False,
            env=env,
        )
        receipt["returncode"] = finished.returncode
        if finished.returncode:
            raise ValueError(f"Experiment exited with status {finished.returncode}")
        payload = json.loads(result.read_text())
        comparison = compare(mode, payload)
        receipt["checks"] = comparison["checks"]
        if comparison["status"] != "PASS":
            raise ValueError("BioGPU base comparison did not pass")
        remaining = max(0.001, 900 - (time.monotonic() - start)) if mode == "quick" else None
        holdout_check = {"metric": "R22 physical-chromosome holdout", "status": "FAIL",
                         "brier_atol": 1e-14}
        comparison["checks"].append(holdout_check)
        subprocess.run(
            [sys.executable, str(experiment.with_name("chromosome_holdout.py")),
             str(input_path(Path(data_arg), CHROMOSOME_WORKBOOK)), "--out", str(staging)],
            timeout=remaining, check=True, env=env,
        )
        actual = json.loads(staging.read_text())
        expected = json.loads(experiment.with_name("expected-chromosome-holdout.json").read_text())
        verify_holdout(actual, expected)
        staging.replace(chromosome_result)
        holdout_check.update(status="PASS", actual=actual["pillars"], expected=expected["pillars"])
        receipt.update(comparison)
        print("PASS  R22 physical-chromosome holdout (4,843 pillars)")
    except (OSError, ImportError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        receipt["error"] = str(error)
        receipt["error_type"] = type(error).__name__
        print(f"FAIL  {error}", file=sys.stderr)
    finally:
        staging.unlink(missing_ok=True)
    receipt["elapsed_seconds"] = round(time.monotonic() - start, 3)
    result_file = out / "compare.json"
    staging = result_file.with_suffix(".tmp")
    staging.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    staging.replace(result_file)
    return 0 if receipt["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
