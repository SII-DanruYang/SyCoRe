"""Verify the exact unbounded terminal thinning equivalence numerically."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats import binom


def linear_fractional_parameters(birth, death, time):
    difference = birth - death
    if abs(difference * time) < 1e-10:
        parameter = birth * time / (1 + birth * time)
        return parameter, parameter
    g = -np.expm1(-difference * time)
    denominator = difference + death * g
    return death * g / denominator, birth * g / denominator


def thinned_rates(birth, death, time, detection):
    a, b = linear_fractional_parameters(birth, death, time)
    denominator = 1 - b * (1 - detection)
    thinned_a = 1 - (1 - a) * detection / denominator
    thinned_b = b * detection / denominator
    if abs(thinned_a - thinned_b) < 1e-10:
        common = thinned_a / (time * (1 - thinned_a))
        return common, common
    # Compute the ratio from the thinned probabilities for near-critical cases.
    difference = (np.log1p(-thinned_a) - np.log1p(-thinned_b)) / time
    scale = difference / (thinned_b - thinned_a)
    return thinned_b * scale, thinned_a * scale


def finite_transition(birth, death, time, states):
    k = np.arange(states, dtype=float)
    generator = np.diag(-(birth + death) * k)
    generator += np.diag(birth * k[:-1], 1) + np.diag(death * k[1:], -1)
    return expm(generator * time)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    states = 120
    k = np.arange(states)
    results = []
    for birth, death, time in [(0, 0, 40), (0, .01, 40), (.002, .005, 80),
                                (.005, .005, 80), (.006, .003, 40)]:
        for detection in [.25, .60, .90, 1.0]:
            rates = thinned_rates(birth, death, time, detection)
            observed = finite_transition(birth, death, time, states) @ binom.pmf(
                k[None, :], k[:, None], detection,
            )
            equivalent = finite_transition(*rates, time, states)
            # Small ancestral states avoid the artificial upper truncation.
            error = float(np.max(np.abs(observed[:9] - equivalent[:9])))
            np.testing.assert_allclose(observed[:9], equivalent[:9], atol=1e-12, rtol=1e-12)
            results.append({"birth": birth, "death": death, "time": time,
                            "detection": detection, "effective_rates": rates, "max_abs_error": error})
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(max(row["max_abs_error"] for row in results))


if __name__ == "__main__":
    main()
