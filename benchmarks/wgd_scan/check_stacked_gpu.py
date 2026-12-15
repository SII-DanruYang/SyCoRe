"""Acceptance check of the retention-stacked scan on one GPU before production.

1. Rescore the committed CPU FP64 dense setting (all 1,128 pairs, 14
   retentions, birth 0.0025, death 0.0075, root 0.20, primary assay) and
   compare with results/wgd_scan/calibrated/multievent_cpu_dense.json.
2. Score one fixed-sigma production setting with the per-retention loop and
   the stacked path (FP32, optional fused kernel) and in FP64, reporting
   wall times and the largest differences.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from multi_event_wgd import (assay_matrices, focal_edges, load_counts, rate_matrices,  # noqa: E402
                             root_prior, scan_pairs, setting_record)
from run_triplication_grid import RETENTIONS  # noqa: E402
from wgd_edge_scan import read_tree  # noqa: E402

DENSE = HERE.parents[1] / "results/wgd_scan/calibrated/multievent_cpu_dense.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", default=[4096])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--skip-loop", action="store_true", help="Skip the slower per-retention loop")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda":
        import cupy as xp
        name = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()

        def sync():
            xp.cuda.Device(0).synchronize()
    else:
        xp, name = np, "CPU"

        def sync():
            pass
    work = args.inputs
    tree = read_tree(work / "grass_dated_overlap.nwk")
    bridge = next(work / n for n in ("bridge.tsv", "family_bridge.tsv") if (work / n).is_file())
    values, groups = load_counts(work / "grass_gene_tree_counts.tsv", tree.tip_names, bridge)
    calibration = json.loads((work / "calibration.json").read_text())["profiles"]
    focal = focal_edges(tree)
    report = {"device": name, "families": len(values)}

    def timed(**kwargs):
        sync()
        started = perf_counter()
        result = scan_pairs(tree, values, xp=xp, groups=groups, **kwargs)
        sync()
        return result, perf_counter() - started

    # 1. Committed dense CPU FP64 reference.
    reference = json.loads(DENSE.read_text())
    ref = reference["grid"][0]
    retention = reference["retention_grid"]
    base, alt = rate_matrices(tree, 64, ref["birth"], ref["death"], retention, focal)
    base, alt = assay_matrices(tree, base, alt, ref["assay"], calibration)
    dense = {}
    for precision in ("float32", "float64"):
        scores, wall = timed(prior=root_prior(ref["root"], 64), base=base, alternatives=alt,
                             batch=args.batch[0], dtype=precision)
        record = setting_record(*scores, focal, False)
        dense[precision] = {
            "wall_s": wall,
            "abs_diff_null": abs(record["null"] - ref["null"]),
            "abs_diff_rho_minus_core_given_sigma": abs(record["rho_minus_core_given_sigma"]
                                                       - ref["rho_minus_core_given_sigma"]),
            "abs_diff_best_pair_gain_over_single": abs(record["best_pair_gain_over_single"]
                                                       - ref["best_pair_gain_over_single"]),
            "same_best_pair": list(record["best_pair_edges"]) == list(ref["best_pair_edges"]),
            "same_best_single": record["best_single_edge"] == ref["best_single_edge"],
        }
        print(precision, dense[precision], flush=True)
    report["dense_cpu_fp64_reference"] = {"reference_wall_s": ref["wall_s"], **dense}

    # 2. One fixed-sigma production setting.
    sigma = focal["sigma"]
    base, alt = rate_matrices(tree, 64, .0033335100774469903, .009435645663908337, RETENTIONS, focal,
                              fixed_sigma_retention=.075)
    base, alt = assay_matrices(tree, base, alt, "primary", calibration)
    common = dict(prior=root_prior(.15, 64), base=base, alternatives=alt, exclude=(sigma,))
    exact, exact_wall = timed(batch=args.batch[0], dtype="float64", **common)
    rows = []
    variants = [(True, False)] if args.skip_loop else [(False, False), (True, False)]
    if args.device == "cuda":
        variants.append((True, True))
    for batch in args.batch:
        for stacked, fused in variants:
            scores, wall = timed(batch=batch, dtype="float32", stacked=stacked, fused=fused, **common)
            diff = max(float(np.abs(scores[3][p] - exact[3][p]).max()) for p in exact[3])
            record = setting_record(*scores, focal, True)
            exact_record = setting_record(*exact, focal, True)
            rows.append({"batch": batch, "stacked": stacked, "fused": fused, "wall_s": wall,
                         "max_abs_pair_group_diff_vs_fp64": diff,
                         "abs_diff_rho_minus_core_vs_fp64": abs(record["rho_minus_core_given_sigma"]
                                                                - exact_record["rho_minus_core_given_sigma"]),
                         "same_best_pair_as_fp64": record["best_pair_edges"] == exact_record["best_pair_edges"]})
            print(rows[-1], flush=True)
    report["fixed_sigma_setting"] = {"fp64_wall_s": exact_wall, "float32": rows}
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
