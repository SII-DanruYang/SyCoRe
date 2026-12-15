"""Independent Monte Carlo calibration of an all-branch WGD test."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import norm

from wgd_edge_scan import Tree, scan, transitions, with_tip_detection


# Dated tree from Karunarathne et al. (2026), repository revision 78db7a1e.
TIPS = ("Cpapaya", "Ahalleri", "Alyrata", "Athaliana", "Aalpina")
TREE = Tree(
    ((), (), (), (), (), (1, 2), (5, 3), (6, 4), (0, 7)),
    (42., 5.644977634, 5.644977634, 11.28995527, 26.64497763,
     5.644977634, 15.35502237, 15.35502237, 0.),
    TIPS,
    TIPS + ("halleri–lyrata", "Arabidopsis", "Brassicaceae", "root"),
)
BIRTH, DEATH = 0.007088018495643354, 0.033133494551657344
ROOT_P = 0.3934693402873666
DETECTION = 0.65
CORRELATION = 0.29
DETECTION_TIP = TIPS.index("Aalpina")
TRUE_EDGE = 7
TRUE_RETENTION = .35
RETENTIONS = (.01, .04, .10, .22, .35, .50, .70)
STATES = 64


def cdf_sample(cdf, parent, rng):
    """Vectorized inverse CDF, with the upper overflow state outside the model."""
    u = rng.random(len(parent))
    low = np.zeros(len(parent), dtype=np.int16)
    high = np.full_like(low, cdf.shape[1])
    while np.any(low < high):
        mid = (low + high) // 2
        right = (low < high) & (u >= cdf[parent, np.minimum(mid, cdf.shape[1] - 1)])
        low = np.where(right, mid + 1, low)
        high = np.where(right, high, mid)
    return low


def simulate(cdf, prior, n, rng):
    accepted = []
    remaining = n
    while remaining:
        batch = max(64, 2 * remaining)
        state = np.zeros((TREE.root + 1, batch), dtype=np.int16)
        state[-1] = rng.choice(len(prior), size=batch, p=prior)
        valid = np.ones(batch, dtype=bool)
        for node in range(TREE.root, len(TIPS) - 1, -1):
            for child in TREE.children[node]:
                state[child] = cdf_sample(cdf[child], np.minimum(state[node], STATES - 1), rng)
                valid &= state[child] < STATES
        tips = state[:len(TIPS)].T
        keep = tips[valid & (tips.sum(1) >= 2) & (tips.max(1) <= 40)][:remaining]
        accepted.append(keep)
        remaining -= len(keep)
    return np.concatenate(accepted)


def detected(base, alternatives, p, r):
    means = np.ones(len(TIPS))
    corr = np.zeros(len(TIPS))
    means[DETECTION_TIP], corr[DETECTION_TIP] = p, r
    return with_tip_detection(TREE, base, alternatives, means, corr)


def estimate_recovery(n_pairs, rng, truth=(DETECTION, CORRELATION)):
    mean, dependence = truth
    if dependence > 0:
        concentration = 1 / dependence - 1
        recovery = rng.beta(mean * concentration, (1 - mean) * concentration, n_pairs)
    else:
        recovery = mean
    seen = rng.binomial(2, recovery, size=n_pairs)
    p = np.clip(seen.mean() / 2, .001, .999)
    r = np.clip((np.mean(seen == 2) - p * p) / (p * (1 - p)), 0., .95)
    return p, r


def statistic(counts, bank, capture=None):
    unique, weights = np.unique(counts, axis=0, return_counts=True)
    best_null = -np.inf
    best_event = np.full(TREE.root - len(TIPS), -np.inf)
    for prior, base, alternatives in bank:
        matrices = (base, alternatives) if capture is None else detected(base, alternatives, *capture)
        null, gains, _ = scan(TREE, unique, prior, *matrices, mode="two_or_more",
                              weights=weights, internal_only=True)
        best_null = max(best_null, null)
        np.maximum(best_event, null + gains[len(TIPS):].max(axis=1), out=best_event)
    return max(0., 2 * (best_event.max() - best_null)), int(len(TIPS) + best_event.argmax())


def assess(scores, reference, alpha=.05):
    heldout = np.asarray([s for s, _ in scores])
    reference = np.sort([s for s, _ in reference])
    p = (1 + len(reference) - np.searchsorted(reference, heldout, side="left")) / (len(reference) + 1)
    rejects = p <= alpha
    hits = int(rejects.sum())
    fraction = hits / len(scores)
    z = norm.ppf(.975)
    denominator = 1 + z * z / len(scores)
    center = (fraction + z * z / (2 * len(scores))) / denominator
    radius = z * np.sqrt(fraction * (1 - fraction) / len(scores) + z * z / (4 * len(scores)**2)) / denominator
    return {
        "rejects": hits,
        "replicates": len(scores),
        "fraction": fraction,
        "conditional_wilson_95": [max(0., center - radius), min(1., center + radius)],
        "declared_brassicaceae_stem": int(sum(hit and edge == TRUE_EDGE for hit, (_, edge) in zip(rejects, scores))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-replicates", type=int, default=511)
    parser.add_argument("--test-replicates", type=int, default=512)
    parser.add_argument("--families", type=int, default=2048)
    parser.add_argument("--capture-pairs", type=int, default=1322)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--detection", type=float, default=DETECTION)
    parser.add_argument("--correlation", type=float, default=CORRELATION)
    parser.add_argument("--seed", type=int, default=627183)
    parser.add_argument("--profile-rates", action="store_true")
    args = parser.parse_args()
    if min(args.calibration_replicates, args.test_replicates, args.families, args.capture_pairs) < 1:
        parser.error("All replication and sample sizes must be positive")
    if not 0 < args.detection <= 1 or not 0 <= args.correlation < 1 or args.seed < 0:
        parser.error("Invalid capture parameters or random seed")
    capture_truth = (args.detection, args.correlation)

    grid = [(BIRTH, DEATH, ROOT_P)]
    if args.profile_rates:
        grid.extend([
            (.75 * BIRTH, DEATH, ROOT_P), (1.25 * BIRTH, DEATH, ROOT_P),
            (BIRTH, .75 * DEATH, ROOT_P), (BIRTH, 1.25 * DEATH, ROOT_P),
            (BIRTH, DEATH, .27), (BIRTH, DEATH, .54),
        ])
    bank = []
    for birth, death, root in grid:
        root_prior = np.r_[0., (1 - root)**np.arange(STATES - 1)]
        root_prior /= root_prior.sum()
        bank.append((root_prior, *transitions(TREE, STATES, birth, death, RETENTIONS)))
    prior, base, alternatives = bank[0]
    thin, thin_alt = detected(base, alternatives, *capture_truth)
    event = list(thin)
    event[TRUE_EDGE] = thin_alt[TRUE_EDGE][RETENTIONS.index(TRUE_RETENTION)]
    rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(6)]

    def draws(generation, size, rng, score_complete, score_calibrated, truth=capture_truth):
        cdf = tuple(np.cumsum(m, axis=1) for m in generation)
        complete, calibrated = [], []
        for _ in range(size):
            data = simulate(cdf, prior, args.families, rng)
            if score_complete:
                complete.append(statistic(data, bank))
            if score_calibrated:
                p, r = estimate_recovery(args.capture_pairs, rng, truth)
                calibrated.append(statistic(data, bank, (p, r)))
        return complete, calibrated

    started = perf_counter()
    complete_ref, _ = draws(base, args.calibration_replicates, rngs[0], True, False)
    print("Complete-detection null reference finished", flush=True)
    pilot = estimate_recovery(args.capture_pairs, rngs[5], capture_truth)
    fitted_null, _ = detected(base, alternatives, *pilot)
    _, corrected_ref = draws(fitted_null, args.calibration_replicates, rngs[1], False, True, pilot)
    print("Learned-detection null reference finished", flush=True)
    complete_test, _ = draws(base, args.test_replicates, rngs[2], True, False)
    missed_test, corrected_test = draws(thin, args.test_replicates, rngs[3], True, True)
    missed_event, corrected_event = draws(event, args.test_replicates, rngs[4], True, True)
    results = {
        "complete_null": assess(complete_test, complete_ref),
        "thinned_null_complete_analysis": assess(missed_test, complete_ref),
        "thinned_null_learned_capture": assess(corrected_test, corrected_ref),
        "thinned_event_complete_analysis": assess(missed_event, complete_ref),
        "thinned_event_learned_capture": assess(corrected_event, corrected_ref),
    }
    output = {
        "families_per_replicate": args.families,
        "capture_pairs_per_replicate": args.capture_pairs,
        "calibration_replicates_per_reference": args.calibration_replicates,
        "test_replicates_per_truth": args.test_replicates,
        "birth": BIRTH,
        "death": DEATH,
        "root_geometric_p": ROOT_P,
        "detection": args.detection,
        "correlation": args.correlation,
        "independent_pilot_detection": pilot[0],
        "independent_pilot_correlation": pilot[1],
        "thinned_tip": TIPS[DETECTION_TIP],
        "true_event_edge": TREE.label[TRUE_EDGE],
        "true_event_retention": TRUE_RETENTION,
        "retention_grid": RETENTIONS,
        "nuisance_grid": grid,
        "seed": args.seed,
        "results": results,
        "raw_max_statistics": {
            "complete_reference": complete_ref,
            "learned_capture_reference": corrected_ref,
            "complete_test": complete_test,
            "missed_test": missed_test,
            "corrected_test": corrected_test,
            "missed_event": missed_event,
            "corrected_event": corrected_event,
        },
        "wall_s": perf_counter() - started,
    }
    pending = args.out.with_suffix(".tmp")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    pending.replace(args.out)
    print(results, flush=True)


if __name__ == "__main__":
    main()
