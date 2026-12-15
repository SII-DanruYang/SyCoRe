"""Recompute held-out scores and matched factor contrasts for the five-fold study."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from grass_detection_sweep import descendant_tips, detection_profile, load_counts
from profile_grass_wgd import build_matrices, candidate_edges
from wgd_edge_scan import add_ascertainment, log_probabilities, read_tree

CANDIDATES = ("null", "rho", "core", "deep")
CELLS = tuple(product((64, 96), (.03, .01)))
INPUTS = {
    "grass_dated_overlap.nwk": "7e6e59772a8ecfd27e14f0624e1aaed2c07dd75a2b21678e56ec0885e867b5fe",
    "grass_gene_tree_counts.tsv": "4a6e775725bd7c58d056da1fc2b080a02058304fd82a8099a13ef519b528c320",
    "markers.json": "fbc53af19c87269d8545ecdeb4fa46f318ef418f7bca2e3c94f1c67a7eb81305",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(tree, rows, prior, matrices):
    values = add_ascertainment(tree, rows, "two_or_more")
    scores = np.concatenate([log_probabilities(tree, values[i:i + 1024], prior, matrices)
                             for i in range(0, len(values), 1024)])
    return scores[:len(rows)] - np.log1p(-np.exp(scores[len(rows):]).sum())


def audit_record(args, cell, fold, candidate, tree, matrix, folds, edges,
                 regimes, detection):
    states, bound = cell
    label = f"s{states}-p{round(bound * 100):02}-fold{fold}-{candidate}"
    previous = cell == (64, .03) and fold > 0
    prefix = (args.original / "records" / f"fold{fold}-{candidate}" if previous
              else args.records / label)
    meta = prefix.with_suffix(".json")
    scores = prefix.with_suffix(".npy")
    r = json.loads(meta.read_text())
    previous_hashes = args.original_hashes
    if previous:
        for path in (meta, scores):
            assert digest(path) == previous_hashes[str(path.relative_to(args.original))]
    else:
        assert r["optimizer"] == "Powell" and r["root_p_min"] == bound
        assert r["maxiter"] == 32
    assert r["optimizer_success"] and r["seed"] == 731 and r["fold"] == fold
    assert r["candidate"] == candidate and r["states"] == states and r["rate_regime"] == "core"
    assert r["root_fitted"] and r["truncate_max"] is None and r["max_observed"] is None
    assert r["train_families"] == 13012 and r["heldout_families"] == 3253
    p = r["root_geometric_p"]
    assert bound <= p <= .98
    assert r["edge"] == (None if candidate == "null" else tree.label[edges[candidate]])
    rates = np.asarray(r["fitted_rates"])
    assert rates.shape == (2, 2) and np.isfinite(rates).all()
    assert np.all((rates >= .0001 - 1e-12) & (rates <= .08 + 1e-12))
    recorded_detection = np.array([r["detected_tip_probabilities"].get(name, 1.)
                                   for name in tree.tip_names])
    np.testing.assert_array_equal(recorded_detection, detection)
    prior = np.r_[0.0, (1 - p) ** np.arange(states - 1)]
    prior /= prior.sum()
    matrices = build_matrices(tree, states, rates[:, 0], rates[:, 1],
                              regimes, edges[candidate], r["retention"] or 0., detection)
    expected = replay(tree, matrix[folds[fold]], prior, matrices)
    observed = np.load(scores, allow_pickle=False)
    assert observed.shape == expected.shape and np.isfinite(observed).all()
    np.testing.assert_allclose(expected, observed, atol=1e-8, rtol=0)
    np.testing.assert_allclose(observed.sum(), r["heldout_log_likelihood"], atol=1e-8, rtol=0)
    training = np.concatenate([indices for i, indices in enumerate(folds) if i != fold])
    train_score = replay(tree, matrix[training], prior, matrices).sum()
    np.testing.assert_allclose(train_score, r["training_log_likelihood"], atol=1e-7, rtol=0)
    return {"label": label, "states": states, "root_min": bound, "fold": fold,
            "candidate": candidate, "root_p": p, "retention": r["retention"],
            "root_at_bound_1e-6": p - bound <= 1e-6,
            "heldout_loglik": float(observed.sum()), "train_loglik": r["training_log_likelihood"],
            "observed_values": len(observed), "heldout_replay_max_abs": float(np.max(np.abs(expected-observed))),
            "training_replay_abs": float(abs(train_score-r["training_log_likelihood"])),
            "nfev": r["function_evaluations"], "legacy_replayed": previous,
            "json_path": str(meta), "json_sha256": digest(meta),
            "npy_path": str(scores), "npy_sha256": digest(scores)}


def contrasts(records):
    cube = {(r["states"], r["root_min"], r["fold"], r["candidate"]): r for r in records}
    cells = []
    root_optimizer_gaps = []
    for states, bound in CELLS:
        for fold in range(5):
            rows = {c: cube[states, bound, fold, c] for c in CANDIDATES}
            row_scores = {c: r["heldout_loglik"] for c, r in rows.items()}
            ranking = sorted(CANDIDATES, key=row_scores.__getitem__, reverse=True)
            gap = row_scores["rho"] - row_scores["core"]
            cells.append({"states": states, "root_min": bound, "fold": fold,
                          "best": ranking[0], "rho_rank": ranking.index("rho")+1,
                          "core_rank": ranking.index("core")+1, "rho_minus_core": gap,
                          "rho_minus_null": row_scores["rho"] - row_scores["null"],
                          "core_minus_null": row_scores["core"] - row_scores["null"],
                          "deep_minus_null": row_scores["deep"] - row_scores["null"]})
            if bound == .03:
                for candidate, r in rows.items():
                    loose = cube[states, .01, fold, candidate]["train_loglik"]
                    if r["train_loglik"] - loose > 1e-3:
                        root_optimizer_gaps.append({"states": states, "fold": fold,
                                                    "candidate": candidate,
                                                    "tight_minus_loose_training": r["train_loglik"] - loose})
    indexed = {(r["states"], r["root_min"], r["fold"]): r["rho_minus_core"] for r in cells}
    paired = [{"fold": fold,
               "states_96_minus_64_at_003": indexed[96, .03, fold] - indexed[64, .03, fold],
               "states_96_minus_64_at_001": indexed[96, .01, fold] - indexed[64, .01, fold],
               "bound_001_minus_003_at_64": indexed[64, .01, fold] - indexed[64, .03, fold],
               "bound_001_minus_003_at_96": indexed[96, .01, fold] - indexed[96, .03, fold]}
              for fold in range(5)]
    return cells, paired, root_optimizer_gaps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with (args.original / "manifest.tsv").open(newline="") as handle:
        args.original_hashes = {r["path"]: r["sha256"] for r in csv.DictReader(handle, delimiter="\t")}
    for name, expected in INPUTS.items():
        assert digest(args.inputs / name) == expected == args.original_hashes[name]
    tree = read_tree(args.inputs / "grass_dated_overlap.nwk")
    counts = load_counts(args.inputs / "grass_gene_tree_counts.tsv", tree.tip_names)
    assert counts.shape == (16265, 50)
    order = np.random.default_rng(731).permutation(len(counts))
    folds = np.array_split(order, 5)
    row_order = args.original / "heldout-row-order.tsv"
    assert digest(row_order) == args.original_hashes[row_order.name]
    with row_order.open(newline="") as handle:
        original_rows = list(csv.DictReader(handle, delimiter="\t"))
    expected = [(fold, offset, int(index)) for fold in range(1, 5)
                for offset, index in enumerate(folds[fold])]
    actual = [(int(row["fold"]), int(row["score_array_position"]),
               int(row["count_matrix_row_zero_based"])) for row in original_rows]
    assert actual == expected
    tips = descendant_tips(tree)
    edges = candidate_edges(tips, "grass")
    regimes = tuple(int(tips[node] <= tips[edges["core"]]) for node in range(tree.root))
    markers = json.loads((args.inputs / "markers.json").read_text())
    early = tips[edges["rho"]] - tips[edges["core"]]
    detection = detection_profile(tree.tip_names, early, "marker-occupancy", None, markers)
    records = []
    for cell, fold, candidate in product(CELLS, range(5), CANDIDATES):
        record = audit_record(args, cell, fold, candidate, tree, counts, folds,
                              edges, regimes, detection)
        records.append(record)
        print(record["label"], record["heldout_replay_max_abs"], flush=True)
    cells, paired, optimizer_gaps = contrasts(records)
    result = {"input_sha256": INPUTS, "folds": [len(fold) for fold in folds],
              "total_holdout_values": sum(r["observed_values"] for r in records),
              "max_heldout_replay_error": max(r["heldout_replay_max_abs"] for r in records),
              "max_training_replay_error": max(r["training_replay_abs"] for r in records),
              "training_nesting_warnings": optimizer_gaps,
              "per_fold_cell": cells, "paired_factor_contrasts": paired, "fits": records}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        main()
