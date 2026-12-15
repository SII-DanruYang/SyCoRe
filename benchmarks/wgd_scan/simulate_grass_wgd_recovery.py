"""Simulate Poaceae-sized trees with a known event and quantify its recovery."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from grass_detection_sweep import descendant_tips, detection_profile, mrca
from wgd_edge_scan import read_tree, scan, transitions, with_tip_detection


def simulate(tree, prior, transition, families, rng):
    states = len(prior)
    cdf = [np.cumsum(matrix, axis=1) for matrix in transition]
    batches = []
    accepted = 0
    attempts = 0
    while accepted < families:
        b = 2 * (families - accepted)
        counts = np.zeros((b, len(tree.children)), dtype=np.int16)
        counts[:, tree.root] = rng.choice(states, size=b, p=prior)
        alive = np.ones(b, dtype=bool)
        for u in range(tree.root, -1, -1):
            for child in tree.children[u]:
                c = rng.random(b)
                counts[:, child] = np.sum(c[:, None] > cdf[child][counts[:, u]], axis=1)
                alive &= counts[:, child] < states
                counts[~alive, child] = 0
        leaves = counts[:, :len(tree.tip_names)]
        keep = alive & (leaves.sum(axis=1) >= 2) & (leaves.max(axis=1) <= 40)
        batches.append(leaves[keep])
        accepted += int(keep.sum())
        attempts += b
        if attempts > 100 * families:
            raise RuntimeError("Low acceptance in conditioned simulation")
    return np.concatenate(batches)[:families]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--markers", type=Path, required=True)
    p.add_argument("--profile", choices=["complete", "marker", "all-early"], required=True)
    p.add_argument("--retention", type=float, required=True)
    p.add_argument("--replicates", type=int, default=32)
    p.add_argument("--families", type=int, default=512)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    t = read_tree(args.tree)
    tips = descendant_tips(t)
    rho = mrca(tips, "Stre_angu", "Oryz_sati")
    core = mrca(tips, "Oryz_sati", "Erag_tef")
    early = tips[rho] - tips[core]
    states = 48
    prior = np.r_[0.0, np.exp(-np.arange(states - 1) / 2)]
    prior /= prior.sum()
    birth, death = 0.0033335100774469903, 0.009435645663908337
    grid = (0.01, 0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70)
    if args.profile == "marker":
        detect = detection_profile(t.tip_names, early, "marker-occupancy", None,
                                   json.loads(args.markers.read_text()))
    else:
        probability = 0.60 if args.profile == "all-early" else 1.0
        detect = detection_profile(t.tip_names, early, "all-early", probability, None)
    base, alt = transitions(t, states, birth, death, grid)
    detected_base, detected_alt = with_tip_detection(t, base, alt, detect)
    before, event = transitions(t, states, birth, death, (args.retention,))
    before, event = with_tip_detection(t, before, event, detect)
    planted = before[:rho] + (event[rho][0],) + before[rho + 1:]
    profile_options = [(base, alt), (detected_base, detected_alt)]
    rng = np.random.default_rng(6289 + round(args.retention * 1000))
    scores = []
    started = perf_counter()
    for i in range(args.replicates):
        data = simulate(t, prior, planted, args.families, rng)
        pattern, weights = np.unique(data, axis=0, return_counts=True)
        results = []
        for current_base, current_alt in profile_options[:1 if args.profile == "complete" else 2]:
            _, gains, _ = scan(t, pattern, prior, current_base, current_alt,
                               mode="two_or_more", weights=weights, internal_only=True)
            rank = np.nanmax(gains[len(t.tip_names):], axis=1)
            rank_index = int(np.argmax(rank) + len(t.tip_names))
            results.append({
                "winner": t.label[rank_index],
                "rho_first": rank_index == rho,
                "core_first": rank_index == core,
                "rho_rank": int(1 + (rank > np.max(gains[rho])).sum()),
                "max_gain": float(rank.max()),
                "rho_minus_core": float(np.max(gains[rho]) - np.max(gains[core])),
            })
        scores.append({"naive": results[0], "aware": results[-1]})
    result = {
        "profile": args.profile,
        "true_rho_retention": args.retention,
        "replicates": args.replicates,
        "families_per_replicate": args.families,
        "states": states,
        "birth": birth,
        "death": death,
        "retention_grid": grid,
        "wall_s": perf_counter() - started,
        "replicate_results": scores,
    }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.profile,args.retention,args.replicates,
          sum(row["aware"]["rho_first"] for row in scores),
          sum(row["naive"]["rho_first"] for row in scores),
          result["wall_s"],flush=True)


if __name__ == "__main__":
    main()
