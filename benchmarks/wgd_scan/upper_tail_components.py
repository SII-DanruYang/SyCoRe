"""Attribute the fold-0 upper-tail correction to its two components.

For a fixed fitted model, the archived likelihood conditions on two or more
copies, with denominator 1 - L.  Conditioning instead on 2 <= total and every
tip count <= m uses denominator A_m - L.  The total correction is therefore

    log[(1 - L) / (A_40 - L)]
      = log[(1 - L) / (A_63 - L)] + log[(A_63 - L) / (A_40 - L)].

The first term is the loss from representing only states 0..63 (out-of-bounds
mass 1 - A_63).  The second term is the representable observation ceiling
A_63 - A_40.  Only the second term may be called an observation-ceiling effect.

This script reads the archived fold-0 fits, replays their held-out scores and
writes a machine-readable record.  It does not refit any parameter and does not
modify the archived files.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from grass_detection_sweep import descendant_tips, detection_profile, load_counts
from wgd_edge_scan import read_tree

from profile_grass_wgd import (
    ascertainment_masses,
    build_matrices,
    candidate_edges,
    complete_logp,
    conditional_logp,
    conditional_logp_truncated,
)

CANDIDATES = ("null", "rho", "core", "deep")


def fitted_model(candidate, fit, archive, tree, tips, markers):
    """Reconstruct the exact fixed parameters used by the archived correction.

    Rates and retention come from the original fold-0 cross-validation fit in
    ``model_fits.jsonl``.  The geometric root parameter comes from the archived
    ``trunc-fixed-fold0.json`` record so that the A_40 - L values are unchanged.
    """
    edges = candidate_edges(tips, "grass")
    edge = edges[candidate]
    detection = np.ones(len(tree.tip_names))
    if markers is not None:
        early = tips[edges["rho"]] - tips[edges["core"]]
        detection = detection_profile(
            tree.tip_names, early, "marker-occupancy", None,
            json.loads(markers.read_text()))
    regimes = tuple(int(tips[node] <= tips[edges["core"]])
                    for node in range(tree.root))
    states = int(fit["states"])
    p = float(archive["root_p"])
    prior = np.r_[0.0, (1 - p) ** np.arange(states - 1)]
    prior /= prior.sum()
    rate = np.asarray(fit["fitted_rates"], dtype=np.float64)
    retention = float(archive["retention"]) if archive["retention"] is not None else 0.0
    matrices = build_matrices(tree, states, rate[:, 0], rate[:, 1],
                              regimes, edge, retention, detection)
    return edge, prior, matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--markers", type=Path)
    parser.add_argument("--fits", type=Path, required=True,
                        help="papers/poaceae-wgd/model_fits.jsonl")
    parser.add_argument("--archive", type=Path, required=True,
                        help="results/wgd_scan/r5-section6/trunc-fixed-fold0.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--states", type=int, default=64)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    np.seterr(divide="ignore", over="ignore", invalid="ignore")

    tree = read_tree(args.tree)
    tips = descendant_tips(tree)
    raw = load_counts(args.counts, tree.tip_names)
    order = np.random.default_rng(args.seed).permutation(len(raw))
    folds = np.array_split(order, 5)
    heldout = folds[args.fold]
    rows = raw[heldout]

    historical = {r["candidate"]: r for r in json.loads(args.archive.read_text())}
    original = {}
    for line in args.fits.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if (record.get("run") == "crossval" and record.get("fold") == args.fold
                and record.get("states") == args.states
                and record.get("output") == f"core_marker_{record['candidate']}_f0_root.json"):
            original[record["candidate"]] = record

    records = []
    for candidate in CANDIDATES:
        fit = original[candidate]
        archived = historical[candidate]
        edge, prior, matrices = fitted_model(
            candidate, fit, archived, tree, tips, args.markers)
        low, a40 = ascertainment_masses(tree, prior, matrices, 40)
        low63, a63 = ascertainment_masses(tree, prior, matrices, args.states - 1)
        if not np.isclose(low, low63, rtol=0, atol=1e-14):
            raise RuntimeError(f"low mass changed with the cap for {candidate}")

        denominator_archived = 1.0 - low
        denominator40 = a40 - low
        denominator63 = a63 - low
        ceiling = float(np.log(denominator63 / denominator40))
        representation = float(np.log(denominator_archived / denominator63))
        total = float(np.log(denominator_archived / denominator40))
        if not np.isclose(total, ceiling + representation, rtol=1e-12, atol=1e-15):
            raise RuntimeError(f"decomposition failed for {candidate}")

        values, _ = conditional_logp(tree, rows, prior, matrices)
        archived_replay = float(values.sum())
        values40, _ = conditional_logp_truncated(tree, rows, prior, matrices, 40)
        values63, _ = conditional_logp_truncated(
            tree, rows, prior, matrices, args.states - 1)

        n = len(rows)
        record = {
            "candidate": candidate,
            "fit_source": fit["output"],
            "root_p_historical": archived["root_p"],
            "states": int(fit["states"]),
            "heldout_families": n,
            "L": low,
            "A40": a40,
            "A63": a63,
            "escape_1_minus_A63": 1.0 - a63,
            "representable_tail_A63_minus_A40": a63 - a40,
            "denominator_archived_1_minus_L": denominator_archived,
            "denominator_m40": denominator40,
            "denominator_m63": denominator63,
            "total_correction_per_family": total,
            "representation_loss_per_family": representation,
            "observation_ceiling_per_family": ceiling,
            "total_correction_sum": total * n,
            "representation_loss_sum": representation * n,
            "observation_ceiling_sum": ceiling * n,
            "pure_observed_tail_at_m63": a63 - a63,
            "m63_minus_archived_per_family": representation,
            "archived_heldout": archived_replay,
            "archived_heldout_in_archive": float(archived["archived_heldout"]),
            "archived_replay_abs_error": abs(
                archived_replay - float(archived["archived_heldout"])),
            "heldout_m40": float(values40.sum()),
            "heldout_m63": float(values63.sum()),
            "delta_m40_vs_archived": float(values40.sum()) - archived_replay,
            "delta_m63_vs_archived": float(values63.sum()) - archived_replay,
        }
        records.append(record)
        print(json.dumps({key: record[key] for key in (
            "candidate", "L", "A40", "A63", "escape_1_minus_A63",
            "representable_tail_A63_minus_A40", "observation_ceiling_sum",
            "representation_loss_sum", "delta_m63_vs_archived")}, allow_nan=False))

    result = {
        "description": (
            "Fold-0 fixed-parameter attribution of the m<=40 correction. "
            "All masses use the represented 64-state chain. Boundaries: state 0 "
            "absorbing; births from state 63 disallowed; the state-63 generator "
            "row sums to -63*lambda, not zero and not a row-normalised chain."),
        "tree": str(args.tree),
        "counts": str(args.counts),
        "markers": str(args.markers) if args.markers else None,
        "fits": str(args.fits),
        "archive": str(args.archive),
        "seed": args.seed,
        "fold": args.fold,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
