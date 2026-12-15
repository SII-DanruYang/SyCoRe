"""Reproduce a 35-taxon legume WGD branch pilot using separately archived dates."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

from Bio import Phylo
import numpy as np

from grass_detection_sweep import descendant_tips
from multi_event_wgd import root_prior
from wgd_edge_scan import (
    add_ascertainment, adjusted, log_probabilities, path_scan, read_tree,
    scan_block_scores, transitions,
)

TREE_MEMBER = "v0.1/ALLMB.tre"
TREE_ARCHIVE_SHA = "286d15e1ee13ea65998827f883fb642aa67f6976bd7d43c5646a81addcbdaf1e"
ALIASES = {"Castanea_mollisima": "Castanea_mollissima"}
KNOWN_MISSING = {"Citrus_sinensis"}
PAPILIONOIDS = {
    "Apios_americana", "Arachis_ipaensis", "Cajanus_cajan", "Cicer_arietinum",
    "Glycine_max", "Lotus_japonicus", "Medicago_truncatula", "Phaseolus_vulgaris",
    "Vigna_radiata",
}
RATES = (.001, .003, .006, .012, .024)
RETENTIONS = (.005, .01, .02, .035, .05, .075, .1, .15, .20, .30, .40, .50, .65, .8)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prune(archive, names, destination):
    if digest(archive) != TREE_ARCHIVE_SHA:
        raise ValueError("Wrong Smith–Brown release bytes")
    with ZipFile(archive) as zipped, zipped.open(TREE_MEMBER) as handle:
        tree = Phylo.read(TextIOWrapper(handle), "newick")
    aliases = {ALIASES.get(name, name): name for name in names}
    occurrences = Counter(tip.name for tip in tree.get_terminals())
    missing = {name for source, name in aliases.items() if occurrences[source] == 0}
    if missing != KNOWN_MISSING or any(occurrences[source] > 1 for source in aliases):
        raise ValueError(f"Unexpected or ambiguous tree coverage: {sorted(missing)}")

    def keep(node):
        if node.is_terminal():
            if node.name not in aliases:
                return None
            node.name = aliases[node.name]
            return node
        children = [result for child in node.clades if (result := keep(child)) is not None]
        if len(children) == 1:
            child = children[0]
            child.branch_length = (child.branch_length or 0.) + (node.branch_length or 0.)
            return child
        if children:
            node.clades = children
            return node
        return None

    tree.root = keep(tree.root)
    tree.root.branch_length = 0.
    distances = [tree.distance(tip) for tip in tree.get_terminals()]
    if max(distances) - min(distances) > 0.1:
        raise ValueError("Expected approximately ultrametric dates in millions of years")
    Phylo.write(tree, destination, "newick", format_branch_length="%1.10f")
    return sorted(missing), [min(distances), max(distances)]


def load_counts(path):
    with path.open(newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        names = next(reader)
        counts = np.asarray([[int(value) for value in row] for row in reader if row])
    if counts.shape != (8324, 36) or len(set(names)) != 36 or np.any(counts < 0):
        raise ValueError("Unexpected restored source matrix")
    return names, counts


def null_score(tree, counts, prior, base):
    values = add_ascertainment(tree, counts, "two_or_more")
    return adjusted(log_probabilities(tree, values, prior, base),
                    np.ones(len(counts)), "two_or_more")


def compare_fold(tree, counts, folds, fold, prior, menus, reference):
    hold = folds == fold
    train = counts[~hold]
    train_scores = {rate: null_score(tree, train, prior, matrices[0])
                    for rate, matrices in menus.items()}
    rate = max(train_scores, key=train_scores.__getitem__)
    base, alt = menus[rate]
    labels, cases, scores = scan_block_scores(
        tree, counts, prior, base, alt, hold, mode="two_or_more")
    assert labels.tolist() == [False, True] and np.isfinite(scores).all()
    train_gains, hold_gains = scores
    choices = [max((i for i, case in enumerate(cases) if case[0] == edge),
                   key=train_gains.__getitem__)
               for edge in sorted({edge for edge, _ in cases})]
    ordered = sorted(choices, key=hold_gains.__getitem__, reverse=True)
    _, path = path_scan(tree, counts[hold], prior, base, alt,
                        [cases[i] for i in choices], mode="two_or_more")
    error = max(abs(path[cases[i]] - hold_gains[i]) for i in choices)
    np.testing.assert_allclose([path[cases[i]] for i in choices], hold_gains[choices],
                               atol=1e-7, rtol=1e-12)
    ranked = [{"edge": tree.label[cases[i][0]], "rank": rank,
               "papilionoid_reference": cases[i][0] == reference,
               "retention": RETENTIONS[cases[i][1]],
               "heldout_gain_over_null": float(hold_gains[i]),
               "training_gain_over_null": float(train_gains[i])}
              for rank, i in enumerate(ordered, 1)]
    return {"fold": fold, "train_families": len(train), "heldout_families": int(hold.sum()),
            "selected_background_rate": rate, "training_null_scores": train_scores,
            "heldout_null_score": float(null_score(tree, counts[hold], prior, base)),
            "path_error": float(error), "branch_ranking": ranked}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--tree-archive", type=Path, required=True)
    p.add_argument("--pruned-tree", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    names, raw = load_counts(args.counts)
    missing, time = prune(args.tree_archive, names, args.pruned_tree)
    tree = read_tree(args.pruned_tree)
    assert set(tree.tip_names) == set(names) - KNOWN_MISSING
    tips = descendant_tips(tree)
    matches = [node for node, descendants in enumerate(tips) if descendants == PAPILIONOIDS]
    if len(matches) != 1 or tree.length[matches[0]] <= 0:
        raise ValueError("The dated tree cannot resolve the reference stem")
    reference = matches[0]
    counts = raw[:, [names.index(name) for name in tree.tip_names]]
    retained = (counts.sum(axis=1) >= 2) & (counts.max(axis=1) <= 40)
    counts = counts[retained]
    folds = np.empty(len(counts), dtype=int)
    for fold, indices in enumerate(np.array_split(np.random.default_rng(731).permutation(len(counts)), 5)):
        folds[indices] = fold
    prior = root_prior(1 - np.exp(-.5), 64)
    menus = {rate: transitions(tree, 64, rate, rate, RETENTIONS) for rate in RATES}
    record = {"source_count_sha256": digest(args.counts), "tree_archive_sha256": digest(args.tree_archive),
              "tree_member": TREE_MEMBER, "pruned_tree_sha256": digest(args.pruned_tree),
              "missing_tips": missing, "aliases": ALIASES, "root_to_tip_myr": time,
              "tips": list(tree.tip_names), "source_families": len(raw),
              "retained_families": len(counts), "reference_edge": tree.label[reference],
              "reference_edge_myr": tree.length[reference], "seed": 731,
              "observed_detection": "complete", "root_states": 64,
              "cases": [compare_fold(tree, counts, folds, fold, prior, menus, reference)
                        for fold in range(5)]}
    args.out.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
