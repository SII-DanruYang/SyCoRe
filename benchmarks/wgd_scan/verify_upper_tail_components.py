"""Independent record test for the fold-0 upper-tail attribution.

The test reads ``upper-tail-components.json`` produced by
``upper_tail_components.py`` and checks the boundary cases directly.  It does
not refit and does not need the count archive.

Boundary record at the top represented state m = 63:
  * pure representable observation tail A_63 - A_63 is exactly zero;
  * the m = 63 score still differs from the archived score by the finite-state
    representation loss 1 - A_63, which is nonzero (null and deep are printed,
    all four fits are checked);
  * ``m63_minus_archived_per_family`` is the signed delta per family and must
    equal ``delta_m63_vs_archived / heldout_families`` exactly.
Also checks the generator boundary: rows 0..62 sum to zero, the state-63 row
sums to -63*lambda, so this is not a row-normalised chain.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CANDIDATES = ("null", "rho", "core", "deep")


def check_generator(states=64, birth=0.0033335100774469903,
                    death=0.009435645663908337):
    sizes = np.arange(states, dtype=np.float64)
    gains = np.diag(sizes[:-1], 1) - np.diag(sizes)
    losses = np.diag(sizes[1:], -1) - np.diag(sizes)
    generator = birth * gains + death * losses
    rows = generator.sum(axis=1)
    if not np.allclose(rows[:-1], 0.0, atol=1e-12, rtol=0):
        raise AssertionError("lower generator rows do not sum to zero")
    expected = -(states - 1) * birth
    if not np.isclose(rows[-1], expected, atol=1e-12, rtol=0):
        raise AssertionError(
            f"top row sum {rows[-1]} != {expected}; chain was row-normalised")
    return float(rows[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", type=Path,
                        help="results/wgd_scan/r5-section6/upper-tail-components.json")
    args = parser.parse_args()
    data = json.loads(args.components.read_text())
    records = {r["candidate"]: r for r in data["records"]}
    if set(records) != set(CANDIDATES):
        raise AssertionError(f"expected four fits, found {sorted(records)}")

    top = check_generator()
    print(f"PASS generator: lower rows 0, top row {top:.12f} = -63*lambda")

    for candidate in CANDIDATES:
        r = records[candidate]
        low, a40, a63 = r["L"], r["A40"], r["A63"]
        n = r["heldout_families"]
        assert 0 < low < a40 < a63 <= 1
        assert a63 - a40 >= 0
        assert 0 < 1 - a63 < 0.01
        assert r["pure_observed_tail_at_m63"] == 0.0
        assert abs(r["observation_ceiling_sum"]) < 1e-9
        assert r["observation_ceiling_per_family"] >= 0
        assert r["representation_loss_sum"] > 0
        assert r["delta_m63_vs_archived"] > 0
        assert abs(r["observation_ceiling_sum"] + r["representation_loss_sum"]
                   - r["total_correction_sum"]) < 1e-9
        assert abs(r["delta_m63_vs_archived"] - r["representation_loss_sum"]) < 1e-6
        assert abs(r["delta_m40_vs_archived"] - r["total_correction_sum"]) < 1e-6
        assert r["archived_replay_abs_error"] < 1e-8
        m63_per_family = r["m63_minus_archived_per_family"]
        delta_per_family = r["delta_m63_vs_archived"] / n
        assert m63_per_family > 0
        assert abs(m63_per_family - delta_per_family) < 1e-12
        print(
            f"PASS {candidate}: L={low:.12f} A40={a40:.12f} A63={a63:.12f} "
            f"1-A63={1-a63:.12e} A63-A40={a63-a40:.3e} "
            f"ceiling/family={r['observation_ceiling_per_family']:.3e} "
            f"representation/family={r['representation_loss_per_family']:.12f} "
            f"m63-archived/family={m63_per_family:.12f} "
            f"delta-heldout/family={delta_per_family:.12f}")

    for candidate in ("null", "deep"):
        r = records[candidate]
        assert r["delta_m63_vs_archived"] / r["heldout_families"] > 0.002
    print("PASS boundary: m=63 pure observation tail is zero; archived "
          "difference is nonzero for null and deep (all four reported above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
