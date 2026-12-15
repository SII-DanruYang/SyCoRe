"""FP64 BioGPU sharded two-event and sigma-conditioned three-event runs."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import socket
from time import perf_counter

import numpy as np

from matched_fp64 import ATOL, INPUT_DIGESTS, RETENTION, RTOL, atomic_json, best_set
from multi_event_wgd import assay_matrices, focal_edges, load_counts, rate_matrices, root_prior, scan_pairs
from wgd_edge_scan import balanced_tree, read_tree, transitions


def prepare(inputs, mode):
    """Use one frozen workload per comparison, in a canonical pair order."""
    rng = np.random.default_rng(731)
    profiles = None
    if inputs is None:
        tree = balanced_tree(16, seed=41)
        counts = np.minimum(rng.poisson(1.1, size=(40, len(tree.tip_names))), 5)
        counts[counts.sum(axis=1) < 2, 0] += 2
        focal = {"sigma": next(i for i in range(tree.root) if tree.children[i])}
        states, retention = 12, (.05, .2, .5)
        birth, death = .06, .12
        rows = np.arange(len(counts))
    else:
        for name, expected in INPUT_DIGESTS.items():
            if sha256((inputs / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input hash mismatch: {name}")
        tree = read_tree(inputs / "grass_dated_overlap.nwk")
        counts, _ = load_counts(inputs / "grass_gene_tree_counts.tsv", tree.tip_names)
        if counts.shape != (16265, 50):
            raise ValueError(f"Unexpected Poaceae panel shape {counts.shape}")
        rows = np.sort(rng.choice(len(counts), 1024, replace=False))
        counts = counts[rows]
        profiles = json.loads((inputs / "calibration.json").read_text())["profiles"]
        focal = focal_edges(tree)
        states, retention = 64, RETENTION
        birth, death = .0033335100774469903, .009435645663908337
    sigma = focal["sigma"]
    exclude = (sigma,) if mode == "conditional3" else ()
    sigma_grid = retention if mode == "conditional3" else (None,)
    pairs = list(combinations((i for i in range(tree.root) if tree.children[i] and i not in exclude), 2))
    bundles = []
    for q in sigma_grid:
        if profiles is None and q is None:
            base, alt = transitions(tree, states, birth, death, retention)
        else:
            base, alt = rate_matrices(tree, states, birth, death, retention, focal, fixed_sigma_retention=q)
        if profiles is not None:
            base, alt = assay_matrices(tree, base, alt, "primary", profiles)
        bundles.append((base, alt))
    definition = {"mode": mode, "states": states, "retention": list(retention), "sigma_edge": sigma,
                  "sigma_retention": list(sigma_grid), "root_p": .15, "birth": birth, "death": death,
                  "seed": 731, "families": len(counts), "pairs": [list(p) for p in pairs],
                  "batch": 512 if inputs else 17, "input_hashes": INPUT_DIGESTS if inputs else None,
                  "row_sha256": sha256(rows.astype("<i8").tobytes()).hexdigest()}
    return definition, tree, counts, root_prior(.15, states), bundles, pairs, exclude


def score(problem, rank, world, xp):
    definition, tree, counts, prior, bundles, pairs, exclude = problem
    start = len(pairs) * rank // world
    stop = len(pairs) * (rank + 1) // world
    owned = pairs[start:stop]
    tails = []
    for base, alt in bundles:
        _, _, _, scores = scan_pairs(tree, counts, prior, base, alt, xp=xp, batch=definition["batch"],
                                     dtype="float64", exclude=exclude, pair_subset=owned)
        tails.append([scores[pair].reshape(-1) for pair in owned])
    width = len(definition["retention"]) ** 2
    return start, stop, np.array(tails).reshape(len(bundles), len(owned), width)


def shard_path(run, rank):
    return run / f"rank-{rank:02d}.json"


def run(args):
    wall = perf_counter()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    group = None
    if "LOCAL_RANK" in os.environ:
        from datetime import timedelta
        import torch.distributed as dist
        dist.init_process_group("gloo", timeout=timedelta(minutes=10))
        group = dist
    try:
        if group:
            config = (args.mode, str(args.inputs), str(args.out), args.repeat, args.cuda)
            configs = [None] * world
            group.all_gather_object(configs, config)
            if any(c != config for c in configs):
                raise ValueError("Mismatched BioGPU mode, inputs, destination, repeats or backend across ranks")
        args.out.mkdir(parents=True, exist_ok=True)
        path = shard_path(args.out, rank)
        if path.exists():
            raise ValueError(f"Use a fresh output directory for a timing replicate: {path}")
        gpu = None
        if args.cuda:
            import cupy as xp
            local = int(os.environ.get("LOCAL_RANK", 0))
            if xp.cuda.runtime.getDeviceCount() == 1:
                local = 0
            xp.cuda.Device(local).use()
            props = xp.cuda.runtime.getDeviceProperties(local)
            gpu = {"name": props["name"].decode(), "pci_bus": props["pciBusID"],
                   "pci_device": props["pciDeviceID"], "pci_domain": props["pciDomainID"]}
        else:
            xp = np
        if group and gpu:
            identity = (socket.gethostname(), gpu["pci_domain"], gpu["pci_bus"], gpu["pci_device"])
            identities = [None] * world
            group.all_gather_object(identities, identity)
            if len(set(identities)) != world:
                raise ValueError("Duplicate GPU assignment")
        problem = prepare(args.inputs, args.mode)
        setup_s = perf_counter() - wall
        started = perf_counter()
        start, stop, first = score(problem, rank, world, xp)
        first_use_s = perf_counter() - started
        started = perf_counter()
        _, _, reference = score(problem, rank, world, xp)
        warmup_s = perf_counter() - started
        np.testing.assert_allclose(reference, first, atol=ATOL, rtol=RTOL)
        if group:
            group.barrier()
        times = []
        for _ in range(args.repeat):
            if group:
                group.barrier()
            started = perf_counter()
            _, _, observed = score(problem, rank, world, xp)
            times.append(perf_counter() - started)
            np.testing.assert_allclose(observed, reference, atol=ATOL, rtol=RTOL)
        if group:
            group.barrier()
        synchronization_done = perf_counter()
        # The output JSON is the rank's checkpoint; its complete write is timed separately.
        atomic_json(path, {"definition": problem[0], "rank": rank, "world": world,
                           "start": start, "stop": stop, "scores": reference.tolist(),
                           "repeat_s": times, "setup_s": setup_s, "first_use_s": first_use_s,
                           "warmup_s": warmup_s,
                           "backend": "cuda" if args.cuda else "cpu", "gpu": gpu,
                           "host": socket.gethostname(), "numpy": np.__version__})
        checkpoint_s = perf_counter() - synchronization_done
        atomic_json(args.out / f"clock-{rank:02d}.json",
                    {"checkpoint_write_s": checkpoint_s, "checkpoint_bytes": path.stat().st_size,
                     "end_to_end_s": perf_counter() - wall})
    finally:
        if group:
            group.destroy_process_group()


def gather(path):
    records = [json.loads(p.read_text()) for p in sorted(path.glob("rank-*.json"))]
    if not records:
        raise ValueError(f"No rank receipts at {path}")
    definition = records[0]["definition"]
    if len(records) != records[0]["world"]:
        raise ValueError(f"Incomplete rank set at {path}")
    layout = len(records)
    parts, clocks = [], []
    for rank, r in enumerate(records):
        if (r["rank"] != rank or r["world"] != layout or r["definition"] != definition
                or r["backend"] != records[0]["backend"]):
            raise ValueError(f"Rank definition mismatch at {path}")
        if (r["start"], r["stop"]) != tuple(len(definition["pairs"]) * k // layout for k in (rank, rank + 1)):
            raise ValueError(f"Incorrect shard bounds at {path}")
        count = r["stop"] - r["start"]
        shape = len(definition["sigma_retention"]), count, len(definition["retention"]) ** 2
        parts.append(np.asarray(r["scores"], dtype=np.float64).reshape(shape))
        clocks.append(json.loads((path / f"clock-{rank:02d}.json").read_text()))
    values = np.concatenate(parts, axis=1).ravel()
    times = np.asarray([r["repeat_s"] for r in records], dtype=np.float64)
    backend = records[0]["backend"]
    gpu_types = []
    if backend == "cuda":
        devices = {(r["host"], r["gpu"]["pci_domain"], r["gpu"]["pci_bus"], r["gpu"]["pci_device"])
                   for r in records}
        if len(devices) != layout:
            raise ValueError(f"GPU receipts do not represent distinct devices at {path}")
        gpu_types = sorted({r["gpu"]["name"] for r in records})
    stats = {"ranks": layout, "scores": len(values), "backend": backend, "gpu_types": gpu_types,
             "ranks_by_host": sorted(Counter(r["host"] for r in records).values()),
             "first_use_s": max((r["first_use_s"] for r in records if "first_use_s" in r), default=None),
             "compute_s_each_repeat": times.max(axis=0).tolist(), "setup_s": max(r["setup_s"] for r in records),
             "warmup_s": max(r["warmup_s"] for r in records),
             "checkpoint_write_s": max(c["checkpoint_write_s"] for c in clocks),
             "checkpoint_bytes_total": sum(c["checkpoint_bytes"] for c in clocks),
             "end_to_end_s": max(c["end_to_end_s"] for c in clocks)}
    return definition, values, stats


def compare(runs, *, cross_backend=False, qualification=False):
    if not runs:
        raise ValueError("Provide at least one receipt directory")
    arms = [gather(run) for run in runs]
    baseline, reference, base_stats = arms[0]
    layouts = [stats["ranks"] for _, _, stats in arms]
    backends = [stats["backend"] for _, _, stats in arms]
    if cross_backend:
        if backends != ["cpu", "cuda"]:
            raise ValueError("Cross-backend comparison requires one CPU then one CUDA arm")
    elif qualification:
        if layouts != [1, 16] or len(set(backends)) != 1:
            raise ValueError("Qualification requires matched backend arms in one-, sixteen-rank order")
    else:
        if layouts != [1, 8, 16] or backends != ["cuda"] * 3:
            raise ValueError("Strong scaling requires CUDA arms in one-, eight-, sixteen-rank order")
        if [stats["ranks_by_host"] for _, _, stats in arms] != [[1], [8], [8, 8]]:
            raise ValueError("Strong scaling requires one host at 1/8 cards and two hosts at 16 cards")
        if len(base_stats["gpu_types"]) != 1 or any(
                stats["gpu_types"] != base_stats["gpu_types"] for _, _, stats in arms):
            raise ValueError("Strong scaling requires a common GPU model")
        if any(len(stats["compute_s_each_repeat"]) != 3 for _, _, stats in arms):
            raise ValueError("Strong scaling requires three completed repeats in each arm")
    reference_time = float(np.median(base_stats["compute_s_each_repeat"]))
    rows = []
    for definition, values, stats in arms:
        if definition != baseline:
            raise ValueError("Use the same workload for every arm")
        np.testing.assert_allclose(values, reference, atol=ATOL, rtol=RTOL)
        if best_set(values) != best_set(reference):
            raise ValueError("Best-score tie set changed")
        row = {**stats, "max_abs_score_disagreement": float(np.max(np.abs(values - reference)))}
        if not qualification:
            speedup = float(reference_time / np.median(stats["compute_s_each_repeat"]))
            row["speedup"] = speedup
            if not cross_backend:
                row["efficiency"] = speedup / stats["ranks"]
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    task = sub.add_parser("run")
    task.add_argument("--out", required=True, type=Path)
    task.add_argument("--inputs", type=Path, help="omit for the synthetic qualification")
    task.add_argument("--mode", required=True, choices=("pairs", "conditional3"))
    task.add_argument("--repeat", type=int, default=3, choices=range(1, 4))
    task.add_argument("--cuda", action="store_true")
    check = sub.add_parser("compare")
    check.add_argument("runs", type=Path, nargs="+")
    comparison = check.add_mutually_exclusive_group()
    comparison.add_argument("--cross-backend", action="store_true",
                            help="verify CPU then CUDA FP64 scores without scaling efficiency")
    comparison.add_argument("--qualification", action="store_true",
                            help="compare 1 and 16 matching backends for numerical qualification")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        result = compare(args.runs, cross_backend=args.cross_backend, qualification=args.qualification)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
