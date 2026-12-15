"""CPU verification of the multi-device grid driver on a tiny synthetic panel.

Checks that (1) the retention-stacked scan equals the per-retention loop,
(2) a driver unit equals the single-setting scanner CLI, (3) eight emulated
devices produce a merged record byte-identical to one device, and (4)
partial runs, killed launchers and a different device count resume to the
same bytes without recomputing finished units.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DRIVER = HERE / "multigpu_grid.py"
REPO = HERE.parents[1]

TREE = ("(((((((Erag_tef:14,Orop_thom:14):9,(Oryz_sati:17,Leer_perr:17):6):12,Phar_lati:35):9,"
        "(Stre_angu:20,Stre_spic:20):24):16,(Join_asce:40,Ecde_mono:40):20):30,"
        "(Typh_lati:45,Anan_como:45):45):30,(Musa_acum:60,Elae_guin:60):60);\n")
RETENTION = ["0.05", "0.2", "0.5"]
STATES = "16"
PLAN = ["--plan", "custom", "--sigma", "0", "0.1", "--rates", "0.003:0.009", "0.004:0.012",
        "--root", "0.15", "0.39", "--assay", "primary", "complete", "--retention", *RETENTION,
        "--states", STATES, "--fp64-checks", "2", "--batch", "96", "--heartbeat", "1"]


def make_inputs(directory, families=320, seed=5):
    from wgd_edge_scan import read_tree
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "grass_dated_overlap.nwk").write_text(TREE)
    taxa = read_tree(directory / "grass_dated_overlap.nwk").tip_names
    rng = np.random.default_rng(seed)
    counts = rng.poisson(1.3, size=(families, len(taxa)))
    counts[counts.sum(axis=1) < 2, 0] += 2
    counts = np.minimum(counts, 9)
    with open(directory / "grass_gene_tree_counts.tsv", "w") as handle:
        handle.write("\t".join(["Family ID", *taxa]) + "\n")
        for i, row in enumerate(counts):
            handle.write("\t".join([f"F{i:05d}", *map(str, row)]) + "\n")
    with open(directory / "family_bridge.tsv", "w") as handle:
        handle.write("family\trice_chromosome\n")
        for i in range(0, families, 3):
            handle.write(f"F{i:05d}\t{(i // 3) % 4 + 1:02d}\n")
    shutil.copyfile(REPO / "results/wgd_scan/calibrated/calibration.json", directory / "calibration.json")


def driver(*args, check=True):
    result = subprocess.run([sys.executable, str(DRIVER), *map(str, args)],
                            capture_output=True, text=True)
    if check and result.returncode not in (0, 2):
        raise RuntimeError(result.stdout + result.stderr)
    return result


def units_state(out):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted((out / "units").glob("unit_*.json"))}


def check_stacked(inputs):
    from multi_event_wgd import (assay_matrices, focal_edges, load_counts, rate_matrices,
                                 root_prior, scan_pairs)
    from wgd_edge_scan import read_tree
    tree = read_tree(inputs / "grass_dated_overlap.nwk")
    values, groups = load_counts(inputs / "grass_gene_tree_counts.tsv", tree.tip_names,
                                 inputs / "family_bridge.tsv")
    calibration = json.loads((inputs / "calibration.json").read_text())["profiles"]
    focal = focal_edges(tree)
    base, alt = rate_matrices(tree, 16, .003, .009, [.05, .2, .5], focal, fixed_sigma_retention=.1)
    base, alt = assay_matrices(tree, base, alt, "primary", calibration)
    worst = {}
    for dtype in ("float64", "float32"):
        runs = [scan_pairs(tree, values, root_prior(.15, 16), base, alt, batch=96, dtype=dtype,
                           groups=groups, exclude=(focal["sigma"],), stacked=s) for s in (False, True)]
        a, b = runs
        worst[dtype] = max(
            float(np.abs(a[1] - b[1]).max()),
            max(float(np.abs(a[2][u] - b[2][u]).max()) for u in a[2]),
            max(float(np.abs(a[3][p] - b[3][p]).max()) for p in a[3]),
        )
    return worst


def check_cli(inputs, merged, scratch):
    """The first driver unit against multi_event_wgd.py for the same setting."""
    unit = merged["units"][0]
    target = scratch / "cli.json"
    subprocess.run([
        sys.executable, str(HERE / "multi_event_wgd.py"), "--tree", inputs / "grass_dated_overlap.nwk",
        "--counts", inputs / "grass_gene_tree_counts.tsv", "--bridge", inputs / "family_bridge.tsv",
        "--calibration", inputs / "calibration.json", "--precision", "float32", "--batch", "96",
        "--states", STATES, "--retention", *RETENTION,
        "--fixed-sigma-retention", str(unit["unit"]["sigma"]),
        "--birth", str(unit["unit"]["birth"]), "--death", str(unit["unit"]["death"]),
        "--root", str(unit["unit"]["root"]), "--assay", unit["unit"]["assay"], "--out", target,
    ], check=True, capture_output=True)
    cli = json.loads(target.read_text())["grid"][0]
    keys = ("null", "rho_minus_core_given_sigma", "best_pair_gain_over_single", "rho_minus_core_single")
    return {k: abs(cli[k] - unit["result"][k]) for k in keys} | {
        "same_best_pair": list(cli["best_pair_edges"]) == unit["result"]["best_pair_edges"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", type=Path, help="Keep the scratch directory here")
    args = parser.parse_args()
    scratch = Path(tempfile.mkdtemp(prefix="multigpu-verify-")) if args.keep is None else args.keep
    scratch.mkdir(parents=True, exist_ok=True)
    inputs = scratch / "inputs"
    make_inputs(inputs)
    report = {}

    report["stacked_vs_loop_max_abs"] = check_stacked(inputs)

    started = time.time()
    one = scratch / "one"
    driver("run", "--inputs", inputs, "--out", one, "--devices", "cpu:1", *PLAN)
    report["one_device_s"] = time.time() - started
    reference = (one / "merged.json").read_bytes()
    merged = json.loads(reference)
    report["units"] = len(merged["units"])
    report["cli_vs_driver"] = check_cli(inputs, merged, scratch)

    started = time.time()
    eight = scratch / "eight"
    driver("run", "--inputs", inputs, "--out", eight, "--devices", "cpu:8", "--cpu-threads", "1", *PLAN)
    report["eight_devices_s"] = time.time() - started
    report["eight_equals_one"] = (eight / "merged.json").read_bytes() == reference
    ranks = {json.loads(p.read_text())["execution"]["rank"] for p in (eight / "units").glob("unit_*.json")}
    report["eight_ranks_used"] = len(ranks)

    # Partial run: each of four workers stops after one unit.
    partial = scratch / "partial"
    driver("run", "--inputs", inputs, "--out", partial, "--devices", "cpu:4", "--stop-after", "1", *PLAN)
    first = units_state(partial)
    report["partial_units"] = len(first)
    # Kill the launcher and its workers mid-run.
    proc = subprocess.Popen([sys.executable, str(DRIVER), "run", "--out", partial, "--devices", "cpu:2",
                             *PLAN], start_new_session=True, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    deadline = time.time() + 120
    while len(units_state(partial)) < len(first) + 2 and time.time() < deadline:
        time.sleep(.2)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    second = units_state(partial)
    report["after_kill_units"] = len(second)
    # Resume with a different device count; no --inputs needed.
    driver("run", "--out", partial, "--devices", "cpu:3", "--cpu-threads", "1", *PLAN)
    final = units_state(partial)
    report["resume_kept_finished_units"] = all(final[name] == value for name, value in second.items())
    report["resume_equals_one"] = (partial / "merged.json").read_bytes() == reference
    report["summary"] = merged["summary"]

    ok = (report["stacked_vs_loop_max_abs"]["float64"] < 1e-9
          and report["stacked_vs_loop_max_abs"]["float32"] < 1e-2
          and max(v for k, v in report["cli_vs_driver"].items() if k != "same_best_pair") < 1e-6
          and report["cli_vs_driver"]["same_best_pair"]
          and report["eight_equals_one"] and report["resume_equals_one"]
          and report["resume_kept_finished_units"]
          and report["partial_units"] < report["after_kill_units"] < report["units"])
    report["passed"] = bool(ok)
    print(json.dumps(report, indent=1, default=str))
    if args.keep is None:
        shutil.rmtree(scratch)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
