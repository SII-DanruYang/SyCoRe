"""Replay the 16 joint-refit held-out arrays from their archived parameters.

The 64-state/0.03 cell has four folds x four candidates, each with 3,253
held-out scores (52,048 finite values).  This script rebuilds each transition
matrix from the archived fitted parameters and count-detection profile, scores
the held-out families by complete pruning, and compares every value with the
archived ``.npy`` record.  It also checks manifest hashes, fold disjointness and
the finite array count.  No parameter is refitted.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from grass_detection_sweep import descendant_tips, load_counts
from wgd_edge_scan import read_tree

from profile_grass_wgd import (
    build_matrices,
    candidate_edges,
    conditional_logp,
)

CANDIDATES = ("null", "rho", "core", "deep")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--markers", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    np.seterr(divide="ignore", over="ignore", invalid="ignore")

    tree = read_tree(args.tree)
    tips = descendant_tips(tree)
    edges = candidate_edges(tips, "grass")
    raw = load_counts(args.counts, tree.tip_names)
    order = np.random.default_rng(731).permutation(len(raw))
    folds = np.array_split(order, 5)
    for i in range(5):
        for j in range(i + 1, 5):
            if np.intersect1d(folds[i], folds[j]).size:
                raise AssertionError(f"folds {i} and {j} overlap")
    if sum(len(f) for f in folds) != len(raw):
        raise AssertionError("folds do not cover the count matrix")

    inputs = {
        "grass_dated_overlap.nwk": args.tree,
        "grass_gene_tree_counts.tsv": args.counts,
        "markers.json": args.markers,
    }
    manifest_errors = []
    manifest_rows = 0
    for line in (args.archive_dir / "manifest.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        kind, rel, expected_bytes, expected_sha = line.split("\t")
        path = inputs[rel] if kind == "inputs" else args.archive_dir / rel
        if not path.is_file():
            manifest_errors.append(f"missing {rel}")
            continue
        data = path.read_bytes()
        manifest_rows += 1
        if len(data) != int(expected_bytes):
            manifest_errors.append(f"{rel}: bytes")
        if hashlib.sha256(data).hexdigest() != expected_sha:
            manifest_errors.append(f"{rel}: sha256")
    if manifest_errors:
        raise AssertionError("manifest errors: " + "; ".join(manifest_errors))

    records = []
    total_values = 0
    max_difference = 0.0
    for fold in (1, 2, 3, 4):
        rows = raw[folds[fold]]
        for candidate in CANDIDATES:
            label = f"fold{fold}-{candidate}"
            record = json.loads((args.archive_dir / "records" / f"{label}.json").read_text())
            archived = np.load(args.archive_dir / "records" / f"{label}.npy",
                               allow_pickle=False)
            if len(archived) != len(rows):
                raise AssertionError(f"{label}: {len(archived)} archived vs {len(rows)} rows")
            state = int(record["states"])
            p = float(record["root_geometric_p"])
            prior = np.r_[0.0, (1 - p) ** np.arange(state - 1)]
            prior /= prior.sum()
            rate = np.asarray(record["fitted_rates"], dtype=np.float64)
            regimes = tuple(int(tips[node] <= tips[edges["core"]])
                            for node in range(tree.root))
            detection = np.ones(len(tree.tip_names))
            for name, value in record["detected_tip_probabilities"].items():
                detection[tree.tip_names.index(name)] = float(value)
            retention = (float(record["retention"])
                         if record["retention"] is not None else 0.0)
            matrices = build_matrices(tree, state, rate[:, 0], rate[:, 1],
                                      regimes, edges[candidate], retention, detection)
            replay, _ = conditional_logp(tree, rows, prior, matrices)
            if not np.all(np.isfinite(archived)) or not np.all(np.isfinite(replay)):
                raise AssertionError(f"{label}: non-finite score")
            difference = float(np.max(np.abs(replay - archived)))
            max_difference = max(max_difference, difference)
            total_values += len(archived)
            records.append({
                "label": label,
                "values": int(len(archived)),
                "replay_sum": float(replay.sum()),
                "archived_sum": float(archived.sum()),
                "max_abs_difference": difference,
                "heldout_log_likelihood": float(record["heldout_log_likelihood"]),
            })
            print(f"{label}: n={len(archived)} max|diff|={difference:.3e}")

    if total_values != 52048:
        raise AssertionError(f"expected 52,048 values, found {total_values}")
    result = {
        "description": "Independent replay of the 16 archived fold 1-4 joint arrays",
        "manifest_rows_checked": manifest_rows,
        "manifest_errors": manifest_errors,
        "folds": [int(len(f)) for f in folds],
        "records": records,
        "total_finite_values": total_values,
        "max_abs_difference": max_difference,
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"PASS {total_values} finite values; max|diff|={max_difference:.3e}; wrote {args.out}")


if __name__ == "__main__":
    main()
