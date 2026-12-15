"""Benchmark all-edge WGD likelihood scanning against full-tree pruning."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from wgd_edge_scan import balanced_tree, full_scan, path_scan, read_tree, scan, transitions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--taxa", type=int, default=128)
    p.add_argument("--families", type=int, default=1024)
    p.add_argument("--states", type=int, default=40)
    p.add_argument("--birth", type=float, default=0.09)
    p.add_argument("--death", type=float, default=0.08)
    p.add_argument("--fit-null-rates", action="store_true", help="Estimate shared rates under the no-event model")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--reference-batch", type=int, default=1024)
    p.add_argument("--reference-cases", type=int, default=0, help="0 means every candidate")
    p.add_argument("--tree", type=Path)
    p.add_argument("--counts", type=Path, help="Tab-separated family-by-taxon matrix with header")
    p.add_argument("--root-count", type=int)
    p.add_argument("--retention", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    p.add_argument("--top", type=int, default=10, help="Number of ranked candidates to save")
    p.add_argument("--bootstrap-replicates", type=int, default=0, help="Resample families with replacement")
    p.add_argument("--bootstrap-checks", type=int, default=1, help="Cached-path reruns, 0 means every replicate")
    p.add_argument("--path", action="store_true", help="Also time all candidates using cached path updates")
    p.add_argument("--compress", action="store_true", help="Score each unique family pattern once")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if bool(args.tree) != bool(args.counts):
        p.error("Provide both a tree and a count table")
    if args.root_count is not None and not 1 <= args.root_count < args.states:
        p.error("The root count must be positive and within the state space")
    if min(args.bootstrap_replicates, args.bootstrap_checks) < 0:
        p.error("Bootstrap replicate and check counts cannot be negative")
    if min(args.batch, args.reference_batch) < 1:
        p.error("Batch sizes must be positive")
    rng = np.random.default_rng(81)
    if args.tree:
        tree = read_tree(args.tree)
        with args.counts.open(newline="") as handle:
            rows = csv.DictReader(handle, delimiter="\t")
            if not all(name in rows.fieldnames for name in tree.tip_names):
                raise ValueError("Count table is missing a tree taxon")
            counts = np.array([[int(row[name]) for name in tree.tip_names] for row in rows])
    else:
        tree = balanced_tree(args.taxa)
        size = rng.uniform(1.5, 5, (args.families, 1))
        counts = np.minimum(rng.poisson(size, (args.families, args.taxa)), args.states - 2)
    if np.any(counts < 0):
        raise ValueError("This benchmark expects complete observations")
    retained = counts.sum(axis=1) >= 2
    counts = counts[retained].astype(np.min_scalar_type(counts.max()))
    families = len(counts)
    weights = None
    if args.compress:
        counts, weights = np.unique(counts, axis=0, return_counts=True)
    prior = np.zeros(args.states)
    if args.root_count is None:
        k = np.arange(args.states - 1)
        prior[1:] = np.exp(-k / 2)
    else:
        prior[args.root_count] = 1
    prior /= prior.sum()
    retention = tuple(args.retention)
    birth, death = args.birth, args.death
    fitting = None
    if args.fit_null_rates:
        if min(birth, death) <= 0:
            p.error("Fitting requires positive starting rates")

        def objective(log_rates):
            base, no_alternatives = transitions(tree, args.states, *np.exp(log_rates), ())
            null, _ = full_scan(tree, counts, prior, base, no_alternatives, [], "two_or_more", weights)
            return -null / families

        started = perf_counter()
        fit = minimize(objective, np.log([birth, death]), method="Nelder-Mead",
                       options={"maxfev": 120, "xatol": 1e-4})
        fitting = {"converged": bool(fit.success), "evaluations": int(fit.nfev),
                   "wall_s": perf_counter() - started}
        if not fit.success:
            raise RuntimeError(f"Null-rate fitting did not converge: {fit.message}")
        birth, death = np.exp(fit.x)
    started = perf_counter()
    base, alter = transitions(tree, args.states, birth, death, retention)
    setup_s = perf_counter() - started
    edges = [(node, j) for node in range(tree.root) if tree.children[node] for j in range(len(retention))]
    if not edges:
        raise ValueError("Need at least one internal branch")
    indices = np.arange(len(edges))
    if args.reference_cases > 0:
        indices = np.linspace(0, len(edges) - 1, min(args.reference_cases, len(edges)), dtype=np.int64)
    selected = [edges[i] for i in indices]
    bootstrap = None
    if args.bootstrap_replicates:
        started = perf_counter()
        probability = np.ones(len(counts)) if weights is None else weights
        bootstrap = np.random.default_rng(82).multinomial(
            families, probability / families, size=args.bootstrap_replicates,
        ).astype(np.min_scalar_type(families))
        draw_s = perf_counter() - started
    started = perf_counter()
    null, scores, boot_scores = scan(
        tree, counts, prior, base, alter, args.batch, "two_or_more", weights,
        internal_only=True, bootstrap=bootstrap,
    )
    fast_s = perf_counter() - started
    print(f"Two-pass scan finished in {fast_s:.3f} s", flush=True)
    started = perf_counter()
    ref_null, ref_scores = full_scan(tree, counts, prior, base, alter, selected, "two_or_more", weights,
                                   batch=args.reference_batch)
    full_s = perf_counter() - started
    expected = np.array([ref_scores[key] for key in selected])
    actual = np.array([scores[key] for key in selected])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-10)
    np.testing.assert_allclose(null, ref_null, atol=1e-7, rtol=1e-10)
    ranked = sorted(edges, key=lambda key: scores[key], reverse=True)
    result = {
        "taxa": len(tree.tip_names),
        "families": families,
        "evaluated_rows": len(counts),
        "states": args.states,
        "birth": birth,
        "death": death,
        "retentions": retention,
        "root_count": args.root_count,
        "tree": args.tree.name if args.tree else "synthetic",
        "null_log_likelihood": null,
        "transition_setup_seconds": setup_s,
        "internal_branches": len(edges) // len(retention),
        "scored_candidates": len(edges),
        "two_pass_wall_s": fast_s,
        "full_pruning_wall_s": full_s,
        "full_pruning_checked_candidates": len(selected),
        "max_abs_log_likelihood_gain_difference": np.max(np.abs(actual - expected)).item(),
        "ranked": [
            {"label": tree.label[u], "retention": retention[j], "log_likelihood_gain": scores[u, j]}
            for u, j in ranked[:args.top]
        ],
        "note": "Fixed rates, one midpoint event per alternative, conditioned on two or more observed copies.",
    }
    if fitting is not None:
        result["null_rate_fit"] = fitting
    if bootstrap is not None:
        n_checks = min(args.bootstrap_checks or len(bootstrap), len(bootstrap))
        actual = np.array([boot_scores[:, u, j] for u, j in edges]).T
        errors = np.empty(n_checks)
        started = perf_counter()
        for i in range(n_checks):
            sampled = bootstrap[i] > 0
            _, boot_ref = path_scan(tree, counts[sampled], prior, base, alter, edges, args.batch,
                                    "two_or_more", bootstrap[i, sampled])
            expected = np.array([boot_ref[key] for key in edges])
            np.testing.assert_allclose(actual[i], expected, atol=1e-6, rtol=1e-10)
            errors[i] = np.max(np.abs(actual[i] - expected))
        boot_ref_s = perf_counter() - started
        best = actual.argmax(axis=1)
        wins = actual[np.arange(len(best)), best] > 0
        best_edges = np.array([u for u, _ in edges])[best]
        winner_counts = np.bincount(best_edges[wins], minlength=tree.root)
        result["bootstrap"] = {
            "replicates": len(best),
            "null_wins": int((~wins).sum()),
            "draw_wall_s": draw_s,
            "cached_path_resamples_checked": n_checks,
            "cached_path_resamples_wall_s": boot_ref_s,
            "max_abs_difference_from_cached_path_resample": errors.max().item(),
            "branch_wins": {tree.label[u]: int(n) for u, n in enumerate(winner_counts) if n},
        }
    if args.path:
        started = perf_counter()
        path_null, path = path_scan(tree, counts, prior, base, alter, edges, args.batch, "two_or_more", weights)
        result["cached_path_wall_s"] = perf_counter() - started
        path_values = np.array([path[key] for key in edges])
        all_values = np.array([scores[key] for key in edges])
        np.testing.assert_allclose(path_values, all_values, atol=1e-6, rtol=1e-10)
        np.testing.assert_allclose(null, path_null, atol=1e-7, rtol=1e-10)
        result["cached_path_max_abs_error"] = np.max(np.abs(path_values - all_values)).item()
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
