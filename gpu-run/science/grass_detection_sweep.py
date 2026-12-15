"""Compare the early rho and core Poaceae branches under imperfect copy detection."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from wgd_edge_scan import full_scan, read_tree, scan, transitions, with_tip_detection


def descendant_tips(tree):
    descendants = [{name} for name in tree.tip_names]
    for children in tree.children[len(tree.tip_names):]:
        descendants.append(set().union(*(descendants[child] for child in children)))
    return descendants


def mrca(tips, *names):
    return next(node for node, descendants in enumerate(tips) if set(names) <= descendants)


def load_counts(path, names):
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        return np.array([[int(row[name]) for name in names] for row in rows], dtype=np.int16)


def detection_profile(taxa, early, group, probability, marker_data):
    result = np.ones(len(taxa))
    skimming = {"Guad_oblo", "Puel_cili"} & early
    if group == "marker-occupancy":
        for name in early:
            result[taxa.index(name)] = marker_data["taxa"][name]["represented"] / marker_data["markers"]
        return result
    elif group == "all-early":
        affected = early
    elif group == "skimming":
        affected = skimming
    elif group == "sequencing-type":
        affected = skimming
        result[taxa.index("Stre_spic")] = 0.75
    else:
        affected = {group}
    for name in affected:
        result[taxa.index(name)] = probability
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--counts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--group", required=True,
                        choices=["all-early", "skimming", "sequencing-type", "marker-occupancy",
                                 "Stre_angu", "Stre_spic", "Phar_lati", "Guad_oblo", "Puel_cili"])
    parser.add_argument("--detection", type=float, nargs="+")
    parser.add_argument("--markers", type=Path, help="Occupancy summary from audit_grass_markers.py")
    parser.add_argument("--states", type=int, default=64)
    parser.add_argument("--max-count", type=int, default=40)
    parser.add_argument("--birth", type=float, default=0.0033335100774469903)
    parser.add_argument("--death", type=float, default=0.009435645663908337)
    parser.add_argument("--refit-null", action="store_true")
    parser.add_argument("--sigma-retention", type=float, nargs="+",
                        help="Profile a Poales triplication before scanning for a second event")
    parser.add_argument("--check", action="store_true", help="Verify both focal scores using full pruning")
    args = parser.parse_args()
    markers = None
    if args.group == "marker-occupancy":
        if not args.markers or args.detection:
            parser.error("Provide --markers by itself for the marker-occupancy scenario")
        markers = json.loads(args.markers.read_text())
    elif not args.detection or args.markers:
        parser.error("Provide --detection for the selected group")

    tree = read_tree(args.tree)
    tips = descendant_tips(tree)
    rho = mrca(tips, "Stre_angu", "Oryz_sati")
    core = mrca(tips, "Oryz_sati", "Erag_tef")
    sigma = mrca(tips, "Typh_lati", "Oryz_sati") if args.sigma_retention else None
    early = tips[rho] - tips[core]
    raw = load_counts(args.counts, tree.tip_names)
    raw = raw[(raw.sum(axis=1) >= 2) & (raw.max(axis=1) <= args.max_count)]
    if not len(raw) or raw.max() >= args.states:
        parser.error("Counts require a larger state space or a different count filter")
    counts, weights = np.unique(raw, axis=0, return_counts=True)
    prior = np.r_[0.0, np.exp(-np.arange(args.states - 1) / 2)]
    prior /= prior.sum()
    retention = (0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8)
    internal = [edge for edge in range(tree.root) if tree.children[edge] and edge != sigma]
    scenarios = []
    for probability in args.detection or [None]:
        started = perf_counter()
        detection = detection_profile(tree.tip_names, early, args.group, probability, markers)
        rates = np.array([args.birth, args.death])
        fit_info = None
        if args.refit_null:
            def objective(log_rates):
                base, alternatives = transitions(tree, args.states, *np.exp(log_rates), ())
                base, alternatives = with_tip_detection(tree, base, alternatives, detection)
                null, _ = full_scan(tree, counts, prior, base, alternatives, [], "two_or_more", weights)
                return -null / len(raw)

            fit = minimize(objective, np.log(rates), method="Nelder-Mead",
                           options={"maxfev": 120, "xatol": 1e-4})
            if not fit.success:
                raise RuntimeError(f"Null fit failed at detection {probability}: {fit.message}")
            rates = np.exp(fit.x)
            fit_info = {"evaluations": int(fit.nfev), "wall_s": perf_counter() - started}
        base, alternatives = transitions(tree, args.states, *rates, retention)
        base, alternatives = with_tip_detection(tree, base, alternatives, detection)
        if sigma is None:
            backgrounds = [base]
        else:
            _, triplication = transitions(tree, args.states, *rates, args.sigma_retention, extra_copies=2)
            backgrounds = [base[:sigma] + (matrix,) + base[sigma + 1:] for matrix in triplication[sigma]]
        nulls, scores = [], []
        for background in backgrounds:
            null, gains, _ = scan(tree, counts, prior, background, alternatives,
                                  mode="two_or_more", weights=weights, internal_only=True)
            nulls.append(null)
            scores.append(null + gains)
        null = float(max(nulls))
        # Preserve exact ordinary-scan gains without introducing cancellation.
        if sigma is not None:
            scores = np.stack(scores)
            gains = np.max(scores, axis=0) - null
        ranking = sorted(internal, key=lambda edge: gains[edge].max(), reverse=True)

        def summarize(edge):
            j = gains[edge].argmax()
            detail = {"edge": tree.label[edge], "rank": ranking.index(edge) + 1,
                      "retention": retention[j], "gain": float(gains[edge, j])}
            if sigma is not None:
                detail["sigma_retention"] = args.sigma_retention[scores[:, edge, j].argmax()]
            return detail

        result = {
            "detection": probability,
            "modified_tips": {name: float(p) for name, p in zip(tree.tip_names, detection) if p < 1},
            "birth": float(rates[0]),
            "death": float(rates[1]),
            "null_log_likelihood": float(null),
            "rho": summarize(rho),
            "core": summarize(core),
            "best": summarize(ranking[0]),
            "null_refit": fit_info,
            "wall_s": perf_counter() - started,
        }
        if sigma is not None:
            result["background_only_sigma_retention"] = args.sigma_retention[np.argmax(nulls)]
        if args.check:
            cases = [(edge, gains[edge].argmax()) for edge in (rho, core)]
            differences = []
            for case in cases:
                index = 0 if sigma is None else scores[:, case[0], case[1]].argmax()
                ref_null, ref = full_scan(tree, counts, prior, backgrounds[index], alternatives, [case],
                                          "two_or_more", weights)
                reference_gain = ref_null + ref[case] - null
                np.testing.assert_allclose(nulls[index], ref_null, rtol=1e-10, atol=1e-6)
                np.testing.assert_allclose(reference_gain, gains[case], rtol=1e-10, atol=1e-6)
                differences.append(abs(reference_gain - gains[case]))
            result["max_reference_difference"] = float(max(differences))
        scenarios.append(result)
        print(probability, result["rho"]["gain"], result["core"]["gain"],
              result["rho"]["rank"], result["core"]["rank"], flush=True)
        args.out.write_text(json.dumps({
            "group": args.group, "taxa": len(tree.tip_names), "families": len(raw),
            "early_taxa": sorted(early), "states": args.states, "max_count": args.max_count,
            "retention_grid": retention, "sigma_retention_grid": args.sigma_retention,
            "sigma_branch": None if sigma is None else tree.label[sigma], "scenarios": scenarios,
        }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
