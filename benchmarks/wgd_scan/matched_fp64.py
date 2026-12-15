"""Matched FP64 Poaceae CPU/GPU benchmark with an exhaustive small-tree check."""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import scipy

from multi_event_wgd import (
    assay_matrices, focal_edges, load_counts, rate_matrices, root_prior, scan_pairs,
)
from wgd_edge_scan import (
    add_ascertainment, adjusted, balanced_tree, log_probabilities, read_tree, transitions,
)

RETENTION = (.01, .04, .10, .22, .40, .65)
SETTINGS = tuple(product((0., .1), (.03, .065, .15, .3934693402873666)))
INPUT_DIGESTS = {
    "grass_dated_overlap.nwk": "7e6e59772a8ecfd27e14f0624e1aaed2c07dd75a2b21678e56ec0885e867b5fe",
    "grass_gene_tree_counts.tsv": "4a6e775725bd7c58d056da1fc2b080a02058304fd82a8099a13ef519b528c320",
    "calibration.json": "ad479c7b4e1f4b5bdabbb6b6a81efc845daf3cbe9d789338cf738d805e621ab3",
}
ATOL = 1e-8
RTOL = 1e-12


def ordered_scores(result):
    _, null, single, double = result
    return np.concatenate([null.ravel(), *[single[e].ravel() for e in sorted(single)],
                           *[double[p].ravel() for p in sorted(double)]])


def best_set(scores):
    return np.flatnonzero(np.isclose(scores, scores.max(), atol=ATOL, rtol=RTOL)).tolist()


def verify_small(xp):
    tree = balanced_tree(8, seed=41)
    rng = np.random.default_rng(731)
    counts = np.minimum(rng.poisson(1.1, size=(40, 8)), 5)
    counts[counts.sum(axis=1) < 2, 0] += 2
    prior = root_prior(.39, 12)
    retention = (.05, .2, .5)
    base, alt = transitions(tree, 12, .06, .12, retention)
    edges = [i for i in range(tree.root) if tree.children[i]]
    augmented = add_ascertainment(tree, counts, "two_or_more")
    weights = np.ones(len(counts))

    def score(overrides):
        background = list(base)
        for edge, slot in overrides:
            background[edge] = alt[edge][slot]
        return adjusted(log_probabilities(tree, augmented, prior, background),
                        weights, "two_or_more")

    slots = range(len(retention))
    reference = np.array([score(()),
                          *[score(((a, i),)) for a, i in product(edges, slots)],
                          *[score(((a, i), (b, j))) for a, b in combinations(edges, 2)
                            for i, j in product(slots, repeat=2)]])
    measured = ordered_scores(scan_pairs(tree, counts, prior, base, alt, xp=xp, batch=17))
    np.testing.assert_allclose(measured, reference, atol=ATOL, rtol=RTOL)
    assert best_set(measured) == best_set(reference)
    return {"candidate_scores": len(reference), "families": len(counts),
            "max_abs_error": float(np.max(np.abs(reference - measured)))}


def atomic_json(path, payload):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, allow_nan=False, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def run(args, xp):
    if not args.inputs or args.rank is None or not args.out:
        raise SystemExit("--inputs, --rank and --out are required for timings")
    if args.out.exists():
        raise SystemExit(f"Use a fresh timing receipt path: {args.out}")
    setup = perf_counter()
    for name, expected in INPUT_DIGESTS.items():
        if sha256((args.inputs / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input hash mismatch: {name}")
    tree = read_tree(args.inputs / "grass_dated_overlap.nwk")
    counts, _ = load_counts(args.inputs / "grass_gene_tree_counts.tsv", tree.tip_names)
    assert counts.shape == (16265, 50)
    # Freeze 1,024 distinct real count rows once, identically across settings and devices.
    rows = np.sort(np.random.default_rng(731).choice(len(counts), 1024, replace=False))
    counts = counts[rows]
    focal = focal_edges(tree)
    sigma, root = SETTINGS[args.rank]
    profiles = json.loads((args.inputs / "calibration.json").read_text())["profiles"]
    base, alt = rate_matrices(tree, 64, .0033335100774469903, .009435645663908337,
                              RETENTION, focal, fixed_sigma_retention=sigma)
    base, alt = assay_matrices(tree, base, alt, "primary", profiles)
    prior = root_prior(root, 64)
    setup_s = perf_counter() - setup

    def once():
        started = perf_counter()
        result = scan_pairs(tree, counts, prior, base, alt, xp=xp, batch=512, dtype="float64",
                            exclude=(focal["sigma"],))
        # scan_pairs returns NumPy on both arms, so receipt includes transfers and completion.
        return perf_counter() - started, ordered_scores(result)

    warmup_s, reference = once()
    result_times = []
    per_repeat = []
    for _ in range(3):
        seconds, values = once()
        np.testing.assert_allclose(values, reference, atol=ATOL, rtol=RTOL)
        assert best_set(values) == best_set(reference)
        result_times.append(seconds)
        per_repeat.append(float(np.max(np.abs(values - reference))))

    n_gpu = None
    if xp is not np:
        n_gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
             "--format=csv,noheader"], text=True).splitlines()
    definition = {
        "rank": args.rank, "sigma_retention": sigma, "root_p": root,
        "retention": RETENTION, "states": 64, "batch": 512, "seed": 731,
        "assay": "primary", "reference_birth": .0033335100774469903,
        "reference_death": .009435645663908337,
        "family_rows_sha256": sha256(rows.astype("<i8").tobytes()).hexdigest(),
        "inputs_sha256": INPUT_DIGESTS, "score_count": len(reference),
    }
    atomic_json(args.out, {"definition": definition, "device": args.device,
                           "repeat_seconds": result_times, "setup_seconds": setup_s,
                           "warmup_seconds": warmup_s, "repeat_max_abs_errors": per_repeat,
                           "best_score_indices": best_set(reference),
                           "scores": reference.tolist(), "hostname": platform.node(),
                           "platform": platform.platform(), "cpu_count": os.cpu_count(),
                           "thread_environment": {key: os.getenv(key) for key in (
                               "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
                           "numpy": np.__version__, "scipy": scipy.__version__,
                           "cupy": None if xp is np else xp.__version__,
                           "visible_cuda": os.getenv("CUDA_VISIBLE_DEVICES"),
                           "gpu_inventory": n_gpu})


def compare(paths):
    a, b = (json.loads(path.read_text()) for path in paths)
    if a["definition"] != b["definition"] or a["device"] != "cpu" or b["device"] != "cuda":
        raise ValueError("Receipts must describe matched CPU then CUDA workloads")
    x, y = np.asarray(a["scores"]), np.asarray(b["scores"])
    np.testing.assert_allclose(y, x, atol=ATOL, rtol=RTOL)
    assert best_set(x) == best_set(y)
    return {"rank": a["definition"]["rank"], "matched_candidates": len(x),
            "max_abs_error": float(np.max(np.abs(x - y))),
            "cpu_seconds_median": float(np.median(a["repeat_seconds"])),
            "gpu_seconds_median": float(np.median(b["repeat_seconds"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "run", "compare"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--rank", type=int, choices=range(len(SETTINGS)))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--receipts", type=Path, nargs=2)
    args = parser.parse_args()
    if args.action == "compare":
        if not args.receipts:
            parser.error("compare requires --receipts CPU_JSON GPU_JSON")
        print(json.dumps(compare(args.receipts)))
        return
    xp = np
    if args.device == "cuda":
        import cupy as xp
        if xp.cuda.runtime.getDeviceCount() != 1:
            parser.error("Expose exactly one CUDA device per worker")
    if args.action == "verify":
        print(json.dumps(verify_small(xp)))
    else:
        run(args, xp)


if __name__ == "__main__":
    main()
