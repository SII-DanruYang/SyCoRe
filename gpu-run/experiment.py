"""Run the R13 fits and the SyCoRe matched FP64 qualification."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SCIENCE = ROOT / "science"
sys.path.insert(0, str(SCIENCE))
from matched_fp64 import ATOL, RTOL, best_set
from state_shard_benchmark import compare as compare_arms, gather

CANDIDATES = ("null", "rho", "core", "deep")
TABLE_CELLS = ((64, .03), (64, .01), (96, .03), (96, .01))
MODES = ("pairs", "conditional3")
ROOT_SUM_TOL = 0.05  # nats, relative to the published unrounded fold sums


def invoke(script, *args, cwd=None):
    subprocess.run([sys.executable, str(script), *(str(x) for x in args)],
                   cwd=cwd, check=True)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fit_root(mode, release, work):
    archive = release / "results/wgd_scan"
    seed_directory = archive / "r5-section6/fold0-root-joint"
    shutil.copytree(SCIENCE / "fit-initial", seed_directory, dirs_exist_ok=True)
    scripts = release / "benchmarks/wgd_scan"
    inputs = release / "root-inputs"
    new = work / "root-fits"
    frozen = archive / "r13-root-factorial/records"
    earlier = archive / "r7-joint-root"
    common = ("--repo", release, "--inputs", inputs, "--out", new)
    if mode == "quick":
        labels = ("s64-p03-fold0-rho", "s64-p03-fold0-core")
        invoke(scripts / "run_root_factorial.py", *common, "--workers", 1, "--task", labels[0])
        invoke(scripts / "run_root_factorial.py", *common, "--workers", 1, "--task", labels[1])
        fits = [read_json(new / f"{label}.json") for label in labels]
        for label, fit in zip(labels, fits):
            if not fit["optimizer_success"] or fit["heldout_families"] != 3253:
                raise ValueError(f"Invalid fresh fit for {label}")
        rho, core = (fit["heldout_log_likelihood"] for fit in fits)
        return {"root_quick_rho_minus_core_nats": rho - core,
                "root_quick_refits": len(fits),
                "root_quick_heldout_families": fits[0]["heldout_families"]}

    workers = int(os.environ.get("SYCORE_FIT_WORKERS", "8"))
    if workers < 1:
        raise ValueError("SYCORE_FIT_WORKERS must be a positive integer")
    invoke(scripts / "run_root_factorial.py", *common, "--workers", workers)

    # R13's native batch excludes the 16 archived S64/.03 fits. Execute their
    # original frozen recipe too so all 80 comparison cells use fresh fits.
    tasks = [(fold, candidate) for fold in range(1, 5) for candidate in CANDIDATES]

    def earlier_refit(task):
        fold, candidate = task
        label = f"fold{fold}-{candidate}"
        target = new / label
        invoke(scripts / "profile_grass_wgd.py",
               "--tree", inputs / "grass_dated_overlap.nwk",
               "--counts", inputs / "grass_gene_tree_counts.tsv",
               "--markers", inputs / "markers.json",
               "--regime", "core", "--candidate", candidate, "--fold", fold,
               "--seed", 731, "--states", 64, "--root-p-min", "0.03",
               "--fit-root", "--optimizer", "Powell", "--maxiter", 32,
               "--init", earlier / "init" / f"{label}.json", "--out", target)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(earlier_refit, tasks))

    scores, error = {}, []
    for states, bound in TABLE_CELLS:
        for fold in range(5):
            for candidate in CANDIDATES:
                old = (states, bound) == (64, .03) and fold > 0
                label = f"fold{fold}-{candidate}" if old else f"s{states}-p{round(bound*100):02d}-fold{fold}-{candidate}"
                observed = read_json(new / f"{label}.json")
                expected = read_json((earlier / "records" if old else frozen) / f"{label}.json")
                if not observed["optimizer_success"] or observed["heldout_families"] != 3253:
                    raise ValueError(f"Invalid fresh fit for {label}")
                a = float(observed["heldout_log_likelihood"])
                b = float(expected["heldout_log_likelihood"])
                error.append(abs(a-b))
                scores[states, bound, fold, candidate] = a

    def gap(states, bound, fold):
        return scores[states, bound, fold, "rho"] - scores[states, bound, fold, "core"]

    metrics = {
        "root_refits": len(scores),
        "root_heldout_scores": len(scores) * 3253,
        "root_each_fit_within_0_05_nats": max(error) <= ROOT_SUM_TOL,
        "root_ten_state_contrasts_lower": sum(gap(96, b, f) < gap(64, b, f)
                                             for b in (.03, .01) for f in range(5)),
    }
    for states, bound in TABLE_CELLS:
        metrics[f"root_pool_{states}_{round(100*bound):02d}"] = sum(gap(states, bound, f) for f in range(5))
    return metrics


def score_fp64(mode, data, work, cuda):
    executable = SCIENCE / "state_shard_benchmark.py"
    fp64_inputs = data / "plant-fp64"
    result = {}
    for case in MODES:
        compared = work / f"{case}-device"
        args = ("run", "--mode", case, "--out", compared, "--repeat", 1)
        if mode == "full":
            args += ("--inputs", fp64_inputs)
        invoke(executable, *args, *(("--cuda",) if cuda else ()))
        definition, values, receipt = gather(compared)
        if receipt["backend"] != ("cuda" if cuda else "cpu"):
            raise ValueError("Device did not match the requested backend")
        if mode == "quick":
            cpu = work / f"{case}-cpu-check"
            invoke(executable, "run", "--mode", case, "--out", cpu, "--repeat", 1)
            if cuda:
                arms = compare_arms([cpu, compared], cross_backend=True)
                disagreement = arms[1]["max_abs_score_disagreement"]
            else:
                _, reference, _ = gather(cpu)
                np.testing.assert_allclose(values, reference, atol=ATOL, rtol=RTOL)
                if best_set(values) != best_set(reference):
                    raise ValueError(f"{case}: CPU repeat changed the best-score tie set")
                disagreement = float(np.max(np.abs(values - reference)))
        else:
            with gzip.open(fp64_inputs / f"{case}-real-cpu-reference.json.gz", "rt") as archive:
                frozen = json.load(archive)
            reference = np.asarray(frozen["scores"], dtype=np.float64).ravel()
            if frozen["definition"] != definition:
                raise ValueError(f"{case}: frozen grid does not match the full declared workload")
            np.testing.assert_allclose(values, reference, atol=ATOL, rtol=RTOL)
            if best_set(values) != best_set(reference):
                raise ValueError(f"{case}: full run changed the frozen best-score tie set")
            disagreement = float(np.max(np.abs(values - reference)))
        receipt["max_abs_score_disagreement"] = disagreement
        receipt["atol"], receipt["rtol"] = ATOL, RTOL
        write_json(work / f"{case}-fp64.json", receipt)
        result[f"{case}_grid_scores"] = len(values)
        result[f"{case}_fp64_parity"] = True
    return result


def score_lineages(data, release, work):
    lineage = release / "lineage-inputs"
    legume_file = work / "legume.json"
    invoke(release / "benchmarks/wgd_scan/legume_location.py",
           "--counts", lineage / "legume_DataS6_gene_count_rosids.tsv",
           "--tree-archive", lineage / "smith-brown-v0.1.zip",
           "--pruned-tree", work / "legume.nwk", "--out", legume_file)
    legume = read_json(legume_file)
    selections = [
        [(rank, row) for rank, row in enumerate(fold["branch_ranking"], 1)
         if row["edge"] == legume["reference_edge"]][0]
        for fold in legume["cases"]
    ]

    brassica = data / "brassicaceae"
    ranks = []
    for fold in range(5):
        receipt = work / f"brassica-fold{fold}.json"
        invoke(SCIENCE / "45_brassicaceae_location.py",
               "--counts", brassica / "arabidopsis_orthoGroups.tab",
               "--tree", brassica / "arabidopsis_datedSpeciesTree.txt",
               "--fold", fold, "--out", receipt)
        observed = read_json(receipt)
        if observed["retained_families"] != 22045:
            raise ValueError("Unexpected Brassicaceae denominator")
        ranks.extend(rank for case in observed["cases"]
                     for rank, row in enumerate(case["heldout_rank"], 1) if row["is_projected_reference"])
    return {
        "legume_families": legume["retained_families"],
        "legume_tips": len(legume["tips"]),
        "legume_ranks": [rank for rank, _ in selections],
        "legume_reference_positive_folds": sum(row["heldout_gain_over_null"] > 0 for _, row in selections),
        "brassica_rank_three_cases": sum(rank == 3 for rank in ranks),
        "brassica_case_count": len(ranks),
    }


def main():
    mode, data, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    cuda = os.environ.get("SYCORE_CUDA") == "1"
    work = Path(mkdtemp(prefix=f"{mode}-", dir=out))
    release = work / "release"
    with zipfile.ZipFile(data / "biogpu-r13-repro.zip") as archive:
        archive.extractall(release)
    metrics = score_fp64(mode, data, work, cuda)
    metrics.update(fit_root(mode, release, work))
    if mode == "full":
        metrics.update(score_lineages(data, release, work))
        baseline = release / "figures-baseline"
        for name in ("build_panels.py", "verify_claims.py", "measured/verify_supplement.py"):
            invoke(baseline / name, cwd=baseline)
        metrics["archival_baseline_verified"] = True
    write_json(out / "results.json", {"compute_device": "cuda" if cuda else "cpu",
                                     "metrics": metrics, "evidence_directory": str(work)})


if __name__ == "__main__":
    main()
