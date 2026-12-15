#!/usr/bin/env python3
"""Profile the fitted root prior on five folds with rates and retention fixed.

This is the partial-computation companion to the R5 section-6 audit.  The
archived joint root refits are available for fold 0 only.  On folds 1-4 the
joint L-BFGS-B path can wander into a rate region where the finite-state matrix
exponential overflows, so this script holds each fold's archived rates and
retention fixed and refits only the geometric root parameter.  It is not a
replacement for the joint refit; see papers/poaceae-wgd/R5-SECTION6.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import profile_grass_wgd as pgw


def mean_prior(p, states):
    v = np.r_[0.0, (1 - p) ** np.arange(states - 1)]
    return float((np.arange(states) @ (v / v.sum())))


def archived_fits(fits_path, results_path):
    """Return {(candidate, fold): record} for the archived fold-specific fits."""
    records = {}
    for line in fits_path.open():
        d = json.loads(line)
        out = d.get("output", "")
        if not out.startswith("core_marker_") or "root" in out or "high" in out or "low" in out:
            continue
        if not out.endswith(".json"):
            continue
        stem = out[:-5]
        parts = stem.split("_")
        try:
            fold = int(parts[-1][1:])
        except ValueError:
            continue
        cand = parts[2]
        if cand in {"null", "rho", "core", "deep"} and fold in range(1, 5):
            records[(cand, fold)] = d
    manuscript = json.load(results_path.open())
    for cand in ("null", "rho", "core", "deep"):
        d = dict(manuscript["root_sensitivity"][f"core_marker_{cand}_f0_root"])
        d["output"] = f"core_marker_{cand}_f0_root.json"
        records[(cand, 0)] = d
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--markers", type=Path, required=True)
    p.add_argument("--fits", type=Path, default=Path("papers/poaceae-wgd/model_fits.jsonl"))
    p.add_argument("--manuscript-results", type=Path,
                   default=Path("papers/poaceae-wgd/manuscript_results.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=731)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tree = pgw.read_tree(args.tree)
    tips = pgw.descendant_tips(tree)
    edges = pgw.candidate_edges(tips, "grass")
    raw = pgw.load_counts(args.counts, tree.tip_names)
    markers = json.load(args.markers.open())
    early = tips[edges["rho"]] - tips[edges["core"]]
    detection = pgw.detection_profile(
        tree.tip_names, early, "marker-occupancy", None, markers)
    regimes = tuple(int(tips[n] <= tips[edges["core"]]) for n in range(tree.root))
    results = []
    for (cand, fold), fit in sorted(archived_fits(args.fits, args.manuscript_results).items()):
        states = int(fit["states"])
        rates = np.asarray(fit["fitted_rates"], dtype=float)
        retention = fit.get("retention") or 0.0
        matrices = pgw.build_matrices(
            tree, states, rates[:, 0], rates[:, 1], regimes, edges[cand],
            retention, detection)
        indices = np.random.default_rng(args.seed).permutation(len(raw))
        folds = np.array_split(indices, 5)
        heldout = folds[fold]
        train, weights = np.unique(raw[np.concatenate(
            [f for i, f in enumerate(folds) if i != fold])], axis=0, return_counts=True)

        def objective(p):
            prior = np.r_[0.0, (1 - p) ** np.arange(states - 1)]
            prior /= prior.sum()
            logp, _ = pgw.conditional_logp(tree, train, prior, matrices)
            return float(-(weights @ logp) / weights.sum())

        opt = minimize_scalar(objective, bounds=(0.01, 0.5), method="bounded",
                              options={"xatol": 1e-5, "maxiter": 60})
        p = float(opt.x)
        prior = np.r_[0.0, (1 - p) ** np.arange(states - 1)]
        prior /= prior.sum()
        values, _ = pgw.conditional_logp(tree, raw[heldout], prior, matrices)
        record = {
            "candidate": cand,
            "fold": fold,
            "states": states,
            "rates_fixed": rates.tolist(),
            "retention_fixed": retention,
            "root_p_profile": p,
            "root_mean_profile": mean_prior(p, states),
            "archived_root_mean": fit.get("root_mean"),
            "training_log_likelihood": float(-opt.fun * weights.sum()),
            "heldout_log_likelihood": float(values.sum()),
            "profile_success": bool(opt.success),
            "profile_iterations": int(getattr(opt, "nfev", -1)),
        }
        (args.out / f"profile_{cand}_f{fold}.json").write_text(
            json.dumps(record, indent=1, allow_nan=False) + "\n")
        results.append(record)
        print(json.dumps({k: record[k] for k in
                          ("candidate", "fold", "root_p_profile",
                           "training_log_likelihood", "heldout_log_likelihood")}),
              flush=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
