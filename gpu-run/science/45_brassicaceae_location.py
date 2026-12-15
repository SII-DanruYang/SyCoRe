"""Run the frozen five-tip Brassicaceae branch-resolution pilot on source counts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from grass_detection_sweep import descendant_tips
from wgd_edge_scan import path_scan, read_tree, scan_block_scores, transitions

RETENTION = (.005, .01, .02, .035, .05, .075, .10, .15, .20, .30, .40, .50, .65, .80)
EXPECTED_TIPS = {"Aalpina", "Ahalleri", "Alyrata", "Athaliana", "Cpapaya"}


def load(path, taxa, fold=0):
    families = set()
    counts = []
    split = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["Family ID"]
            if name in families:
                raise ValueError(f"Duplicate family {name}")
            families.add(name)
            values = [int(row[taxon]) for taxon in taxa]
            if min(values) < 0:
                raise ValueError(f"Negative copy count in {name}")
            if sum(values) < 2 or max(values) > 40:
                continue
            counts.append(values)
            split.append(int.from_bytes(sha256(name.encode()).digest(), "big") % 5 == fold)
    return len(families), np.asarray(counts), np.asarray(split)


def score(tree, counts, split, rate, states, reference_edge):
    prior = np.r_[0., np.exp(-np.arange(states - 1) / 2)]
    prior /= prior.sum()
    base, alt = transitions(tree, states, rate, rate, RETENTION)
    labels, cases, scores = scan_block_scores(tree, counts, prior, base, alt, split, mode="two_or_more")
    assert labels.tolist() == [False, True] and np.isfinite(scores).all()
    train, test = scores
    edges = {case[0] for case in cases}
    choices = [max((i for i, case in enumerate(cases) if case[0] == edge), key=train.__getitem__)
               for edge in sorted(edges)]
    ordered = sorted(choices, key=test.__getitem__, reverse=True)
    _, ref = path_scan(tree, counts[split], prior, base, alt, [cases[i] for i in choices],
                       mode="two_or_more")
    error = max(abs(ref[cases[i]] - test[i]) for i in choices)
    if error > 1e-7:
        raise ValueError("Held-out branch scores disagree with the path update")
    return {
        "rate": rate, "states": states, "reference_path_error": error, "path_checks": len(choices),
        "heldout_rank": [
            {"edge": tree.label[cases[i][0]], "is_projected_reference": cases[i][0] == reference_edge,
             "retention_chosen_on_training": RETENTION[cases[i][1]],
             "train_gain_over_null": float(train[i]), "test_gain_over_null": float(test[i])}
            for i in ordered],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), default=0,
                        help="Held-out SHA-256 remainder, defaults to the archived pilot remainder")
    args = parser.parse_args()
    tree = read_tree(args.tree)
    if set(tree.tip_names) != EXPECTED_TIPS:
        raise ValueError("This benchmark requires the frozen five-tip tree")
    ingroup = EXPECTED_TIPS - {"Cpapaya"}
    matching = [i for i, tips in enumerate(descendant_tips(tree)) if set(tips) == ingroup]
    if len(matching) != 1:
        raise ValueError("Expected exactly one observed Brassicaceae stem")
    all_families, counts, split = load(args.counts, tree.tip_names, args.fold)
    if all_families != 22083 or len(counts) != 22045:
        raise ValueError("Frozen archive row count differs")
    output = {
        "source_sha256": {key: sha256(path.read_bytes()).hexdigest()
                          for key, path in (("counts", args.counts), ("tree", args.tree))},
        "tips": list(tree.tip_names), "input_families": all_families, "retained_families": len(counts),
        "train_families": int((~split).sum()), "test_families": int(split.sum()),
        "alpha_beta_projection": tree.label[matching[0]],
        "cases": [score(tree, counts, split, rate, states, matching[0])
                  for rate, states in ((.0118, 64), (.0109, 64), (.0238, 64), (.0118, 96))],
    }
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
