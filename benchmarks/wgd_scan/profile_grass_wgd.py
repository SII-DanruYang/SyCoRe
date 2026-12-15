"""Fit competing WGD models on training families and score untouched families."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import binom

from grass_detection_sweep import descendant_tips, detection_profile, load_counts, mrca
from wgd_edge_scan import add_ascertainment, log_probabilities, normalized, read_tree


def candidate_edges(tips, panel):
    if panel == "brassicaceae":
        return {
            "null": None,
            "alpha": mrca(tips, "Aalpina", "Athaliana"),
            "arabidopsis": mrca(tips, "Ahalleri", "Athaliana"),
            "halleri_lyrata": mrca(tips, "Ahalleri", "Alyrata"),
        }
    return {
        "null": None,
        "rho": mrca(tips, "Oryz_sati", "Stre_angu"),
        "core": mrca(tips, "Oryz_sati", "Erag_tef"),
        "pharus": mrca(tips, "Oryz_sati", "Phar_lati"),
        "puelia": mrca(tips, "Oryz_sati", "Puel_cili"),
        "poales": mrca(tips, "Oryz_sati", "Typh_lati"),
        "streptochaeta": mrca(tips, "Stre_angu", "Stre_spic"),
        "deep": mrca(tips, "Oryz_sati", "Nymp_colo"),
    }


def build_matrices(tree, states, birth, death, excess, edge, retention, detection):
    """One finite-chain transition per edge, including the fitted event and observed tips."""
    sizes = np.arange(states, dtype=np.float64)
    gains = np.diag(sizes[:-1], 1) - np.diag(sizes)
    losses = np.diag(sizes[1:], -1) - np.diag(sizes)
    cache = {}
    matrices = []
    for child, time in enumerate(tree.length[:-1]):
        regime = excess[child]
        key = (regime, time)
        if key not in cache:
            generator = birth[regime] * gains + death[regime] * losses
            cache[key] = np.maximum(expm(generator * (time / 2)), 0)
        half = cache[key]
        if child == edge:
            adds = sizes[None, :] - sizes[:, None]
            event = binom.pmf(adds, sizes[:, None], retention)
            matrix = half @ event @ half
        else:
            matrix = half @ half
        if child < len(tree.tip_names) and detection[child] < 1:
            emission = binom.pmf(sizes[None, :], sizes[:, None], detection[child])
            matrix = matrix @ emission
        matrices.append(matrix)
    return matrices


def complete_logp(tree, counts, prior, matrices):
    """Prune complete rows, gathering terminal likelihoods directly by observed count."""
    ntips = len(tree.tip_names)
    transposed = [np.ascontiguousarray(matrix.T) for matrix in matrices]
    inside = [None] * len(tree.children)
    log_scale = np.zeros(len(counts))
    for node in range(ntips, len(inside)):
        values = np.ones((len(counts), len(prior)))
        for child in tree.children[node]:
            if child < ntips:
                values *= transposed[child][counts[:, child]]
            else:
                values *= inside[child] @ transposed[child]
                inside[child] = None
        inside[node], scale = normalized(values)
        log_scale += np.log(scale)
    return log_scale + np.log(inside[tree.root] @ prior)


def conditional_logp(tree, counts, prior, matrices, batch=1024):
    augmented = add_ascertainment(tree, counts, "two_or_more")
    values = np.concatenate([
        complete_logp(tree, augmented[i:i + batch], prior, matrices)
        for i in range(0, len(augmented), batch)
    ])
    exclude = np.exp(values[len(counts):]).sum()
    return values[:len(counts)] - np.log1p(-exclude), float(exclude)


def ascertainment_masses(tree, prior, matrices, max_observed):
    """Return L = P(sum<2) and A_m = P(every tip count <= m).

    Both probabilities are for the represented finite chain at fixed numerical
    parameters.  L is the archived all-zero/one-copy mass.  A_m is obtained by
    one pruning pass with each tip emission replaced by its cumulative mass over
    0..m, so A_m includes the low mass L.  The observation ceiling at m
    corresponds to A_m - L; the finite-state representation loss is 1 - A_63
    when the chain has states 0..63.
    """
    if max_observed < 0:
        raise ValueError("max_observed must be non-negative")
    ntips = len(tree.tip_names)
    excluded = np.vstack((np.zeros((1, ntips), dtype=np.int64),
                          np.eye(ntips, dtype=np.int64)))
    log_values = log_probabilities(tree, excluded, prior, matrices)
    log_p_low = float(logsumexp(log_values))

    transposed = [np.ascontiguousarray(matrix.T) for matrix in matrices]
    inside = [None] * len(tree.children)
    log_scale = 0.0
    for node in range(ntips, len(inside)):
        values = np.ones((1, len(prior)))
        for child in tree.children[node]:
            if child < ntips:
                values *= transposed[child][:max_observed + 1].sum(axis=0)[None, :]
            else:
                values *= inside[child] @ transposed[child]
                inside[child] = None
        inside[node], scale = normalized(values)
        log_scale += np.log(scale[0])
    log_p_all = float(log_scale + np.log(inside[tree.root] @ prior)[0])
    p_low = float(np.exp(min(log_p_low, 0.0))) if np.isfinite(log_p_low) else 1.0
    p_all = float(np.exp(min(log_p_all, 0.0))) if np.isfinite(log_p_all) else 0.0
    return p_low, p_all


def truncated_ascertainment(tree, prior, matrices, max_observed):
    """Exact finite-model probability of the two-or-more and max<=m filter.

    The existing two_or_more conditioning omits the upper per-taxon filter used
    to build the count panel.  For the represented finite chain, the omitted
    probability is P(sum < 2) + P(any tip > m).  The first term is the usual
    all-zero/one-copy correction.  The second is one minus the probability that
    every tip is at most m, which is a single pruning pass with each tip
    emission replaced by its cumulative mass over 0..m.
    """
    p_low, p_all = ascertainment_masses(tree, prior, matrices, max_observed)
    p_upper = max(0.0, 1.0 - p_all)
    denominator = p_all - p_low
    if not np.isfinite(denominator) or denominator <= 0:
        denominator = 0.0
    return p_low, p_upper, denominator


def conditional_logp_truncated(tree, counts, prior, matrices, max_observed, batch=1024):
    """Condition on 2 <= total observed copies and every tip count <= max_observed."""
    p_low, p_upper, denominator = truncated_ascertainment(tree, prior, matrices, max_observed)
    if denominator <= 0 or not np.isfinite(denominator):
        return np.full(len(counts), -1e12), 1.0
    values = np.concatenate([
        complete_logp(tree, counts[i:i + batch], prior, matrices)
        for i in range(0, len(counts), batch)
    ])
    return values - np.log(denominator), float(p_low + p_upper)


def fit_model(tree, prior, edge, detection, regimes, train, weights, fit_root, root_p_min, initial,
              start_retention, truncate_max=None, rate_max=0.08, maxiter=120, p_max=0.98,
              optimizer="L-BFGS-B"):
    groups = max(regimes) + 1
    nstates = len(prior)
    rate_parameters = 2 * groups

    def root_prior(x):
        if not fit_root:
            return prior
        p = x[rate_parameters]
        v = np.r_[0.0, (1 - p) ** np.arange(nstates - 1)]
        return v / v.sum()

    def matrices(x):
        rate = np.exp(x[:rate_parameters]).reshape(groups, 2)
        retention = x[-1] if edge is not None else 0
        return build_matrices(tree, nstates, rate[:, 0], rate[:, 1],
                              regimes, edge, retention, detection)

    def objective(x):
        if truncate_max is None:
            logp, _ = conditional_logp(tree, train, root_prior(x), matrices(x))
        else:
            logp, _ = conditional_logp_truncated(
                tree, train, root_prior(x), matrices(x), truncate_max)
        if not np.all(np.isfinite(logp)):
            return 1e12
        return -(weights @ logp) / weights.sum()

    rate_start = np.tile(np.log([0.0035, 0.009]), groups)
    if initial:
        rate_start = np.log(np.asarray(initial["fitted_rates"])).ravel()
    bounds = [(np.log(0.0001), np.log(rate_max))] * len(rate_start)
    if fit_root:
        root_start = initial.get("root_geometric_p", .06) if initial else 1 - np.exp(-0.5)
        rate_start = np.r_[rate_start, root_start]
        bounds.append((root_p_min, p_max))
    if edge is None:
        start = rate_start
    else:
        q0 = start_retention
        if q0 is None:
            q0 = initial["retention"] if initial else 0.25
        start = np.r_[rate_start, q0]
        bounds.append((0.0, 0.98))
    if optimizer == "Powell":
        opt = minimize(objective, start, method="Powell", bounds=bounds,
                       options={"maxiter": maxiter, "xtol": 1e-6, "ftol": 1e-9})
    else:
        opt = minimize(objective, start, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": maxiter, "maxls": 40, "ftol": 1e-10, "gtol": 5e-7})
    if not np.isfinite(opt.fun) or opt.fun >= 1e12 or not np.all(np.isfinite(opt.x)):
        raise RuntimeError(f"Optimizer returned no finite fit: {opt.message}")
    return opt, matrices(opt.x), root_prior(opt.x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--counts", type=Path, required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--panel", choices=["grass", "brassicaceae"], default="grass")
    p.add_argument("--regime", choices=["shared", "core"], default="shared")
    p.add_argument("--markers", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--states", type=int, default=64)
    p.add_argument("--max-observed", type=int)
    p.add_argument("--truncate-max", type=int,
                   help="Condition the likelihood on every tip count <= this value (exact finite-model correction)")
    p.add_argument("--rate-max", type=float, default=0.08,
                   help="Upper bound on birth and death rates in the optimizer")
    p.add_argument("--maxiter", type=int, default=120,
                   help="Maximum L-BFGS-B iterations")
    p.add_argument("--p-max", type=float, default=0.98,
                   help="Upper bound on the fitted root geometric parameter")
    p.add_argument("--optimizer", choices=["L-BFGS-B", "Powell"], default="L-BFGS-B")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--fold", type=int, choices=range(5), default=0)
    p.add_argument("--fit-root", action="store_true")
    p.add_argument("--root-p-min", type=float, default=.03)
    p.add_argument("--init", type=Path, help="Start from a fit of the same model")
    p.add_argument("--start-retention", type=float)
    args = p.parse_args()
    tree = read_tree(args.tree)
    tips = descendant_tips(tree)
    edges = candidate_edges(tips, args.panel)
    if args.candidate not in edges:
        p.error(f"The panel supports these candidates: {', '.join(edges)}")
    if args.panel == "brassicaceae" and (args.markers or args.regime != "shared"):
        p.error("The Brassicaceae panel uses complete detection and shared rates")
    edge = edges[args.candidate]
    detection = np.ones(len(tree.tip_names))
    if args.markers:
        early = tips[edges["rho"]] - tips[edges["core"]]
        detection = detection_profile(tree.tip_names, early, "marker-occupancy", None,
                                      json.loads(args.markers.read_text()))
    regimes = tuple(int(args.regime == "core" and tips[node] <= tips[edges["core"]])
                    for node in range(tree.root))
    raw = load_counts(args.counts, tree.tip_names)
    if args.max_observed is not None:
        raw = raw[raw.max(axis=1) <= args.max_observed]
    if raw.max() >= args.states or np.any(raw.sum(axis=1) < 2):
        p.error("The states and family totals must cover the observed counts")
    indices = np.random.default_rng(args.seed).permutation(len(raw))
    folds = np.array_split(indices, 5)
    heldout = folds.pop(args.fold)
    train, weights = np.unique(raw[np.concatenate(folds)], axis=0, return_counts=True)
    prior = np.r_[0.0, np.exp(-np.arange(args.states - 1) / 2)]
    prior /= prior.sum()

    started = perf_counter()
    initial = json.loads(args.init.read_text()) if args.init else None
    opt, matrices, prior = fit_model(tree, prior, edge, detection, regimes, train, weights,
                                    args.fit_root, args.root_p_min, initial, args.start_retention,
                                    args.truncate_max, args.rate_max,
                                    args.maxiter, args.p_max, args.optimizer)
    if args.truncate_max is None:
        values, exclude = conditional_logp(tree, raw[heldout], prior, matrices)
        p_low, p_upper, denominator = None, None, None
    else:
        p_low, p_upper, denominator = truncated_ascertainment(
            tree, prior, matrices, args.truncate_max)
        values, exclude = conditional_logp_truncated(
            tree, raw[heldout], prior, matrices, args.truncate_max)
    sample = raw[heldout[:64]]
    if args.truncate_max is None:
        augmented = add_ascertainment(tree, sample, "two_or_more")
        ref = log_probabilities(tree, augmented, prior, matrices)
        expected = ref[:len(sample)] - np.log1p(-np.exp(ref[len(sample):]).sum())
    else:
        expected = complete_logp(tree, sample, prior, matrices) - np.log(denominator)
    error = float(np.max(np.abs(expected - values[:len(sample)])))
    np.testing.assert_allclose(expected, values[:len(sample)], atol=1e-9, rtol=1e-11)
    rate = np.exp(opt.x[:2 * (1 + max(regimes))]).reshape(-1, 2)
    result = {
        "candidate": args.candidate,
        "panel": args.panel,
        "max_observed": args.max_observed,
        "truncate_max": args.truncate_max,
        "edge": tree.label[edge] if edge is not None else None,
        "rate_regime": args.regime,
        "seed": args.seed,
        "fold": args.fold,
        "states": args.states,
        "detected_tip_probabilities": {name: float(value) for name, value in zip(tree.tip_names, detection) if value < 1},
        "train_families": int(weights.sum()),
        "heldout_families": len(values),
        "fitted_rates": rate.tolist(),
        "root_mean": float(np.arange(len(prior)) @ prior),
        "root_fitted": args.fit_root,
        "root_geometric_p": float(opt.x[2*(1 + max(regimes))]) if args.fit_root else 1-np.exp(-.5),
        "start_retention": args.start_retention,
        "retention": float(opt.x[-1]) if edge is not None else None,
        "training_log_likelihood": float(-opt.fun * weights.sum()),
        "heldout_log_likelihood": float(values.sum()),
        "excluded_probability": exclude,
        "ascertainment_low_probability": p_low,
        "ascertainment_upper_probability": p_upper,
        "ascertainment_denominator": denominator,
        "function_evaluations": opt.nfev,
        "optimizer_iterations": opt.nit,
        "reference_max_abs_error": error,
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "wall_s": perf_counter() - started,
    }
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.save(args.out.with_suffix(".npy"), values, allow_pickle=False)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
