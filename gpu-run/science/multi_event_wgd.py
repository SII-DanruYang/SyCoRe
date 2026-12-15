"""Exhaustive discrete one- and two-event WGD likelihoods on NumPy or CUDA."""
import argparse
import csv
import json
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from grass_detection_sweep import descendant_tips, mrca
from wgd_edge_scan import add_ascertainment, read_tree, transitions, with_tip_detection


CUDA_RATIO = r"""
extern "C" __global__ void log_ratio(
    const float* context, const float* bank, const float* original,
    float* result, int rows, int grid, int states
) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int item = thread / 32;
    const int lane = thread % 32;
    if (item >= rows * grid) return;
    const int family = item / grid;
    float proposed = 0.0f;
    float background = 0.0f;
    for (int i = lane; i < states; i += 32) {
        const float weight = context[family * states + i];
        proposed = fmaf(weight, bank[item * states + i], proposed);
        background = fmaf(weight, original[family * states + i], background);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        proposed += __shfl_down_sync(0xffffffff, proposed, offset);
        background += __shfl_down_sync(0xffffffff, background, offset);
    }
    if (lane == 0) result[item] = logf(proposed) - logf(background);
}
"""


def scan_pairs(tree, counts, prior, base, alternatives, *, xp=np, batch=2048,
               dtype="float64", anchors=None, mode="two_or_more", groups=None, exclude=(),
               fused=False, stacked=True, progress=None, pair_subset=None):
    """Return absolute group likelihoods for 0, 1, or 2 distinct internal WGD edges.

    Insert the first event and update its path to the root. A preorder pass
    gives the conditional context for every second edge in one traversal.
    Reuse baseline second-edge projections wherever its subtree is unchanged.

    With ``stacked`` the retentions of the first event form a leading batch
    axis, so one traversal per anchor edge replaces one per anchor retention.
    Every elementwise operation, scale and FP64 accumulation is the same as
    in the per-retention loop (``stacked=False``); only the order of the
    matrix-product reductions can differ. ``progress(done, total)`` is
    called after each family batch. Optional ``pair_subset`` restricts scoring
    to a shard of the canonical ascending edge pairs.
    """
    edges = tuple(i for i in range(tree.root) if tree.children[i] and i not in exclude)
    allowed = set(edges if anchors is None else anchors)
    if not allowed <= set(edges):
        raise ValueError("Anchors must be internal edges")
    pairs = [(a, b) for a, b in combinations(edges, 2) if a in allowed or b in allowed]
    if pair_subset is not None:
        selected = set(pair_subset)
        if not selected <= set(pairs):
            raise ValueError("Pair shard contains an ineligible or non-canonical pair")
        pairs = [pair for pair in pairs if pair in selected]
    partners = {a: [] for a in edges if a in allowed}
    for a, b in pairs:
        if a in allowed:
            partners[a].append((b, False))
        else:
            partners[b].append((a, True))
    parents = {child: u for u, children in enumerate(tree.children) for child in children}
    if batch <= 0 or not 0 <= counts.max() < len(prior):
        raise ValueError("Invalid batch or copy number outside the state space")
    augmented = add_ascertainment(tree, counts, mode)
    if groups is None:
        groups = np.zeros(len(counts), dtype=int)
    labels, group_index = np.unique(groups, return_inverse=True)
    sizes = np.bincount(group_index)
    if len(group_index) != len(counts):
        raise ValueError("Expected one group per family")
    n, k, g = len(counts), len(prior), len(alternatives[edges[0]])
    kernel = xp.RawKernel(CUDA_RATIO, "log_ratio") if fused and xp is not np and dtype == "float32" else None
    prior = xp.asarray(prior, dtype=dtype)
    transition = tuple(xp.asarray(a, dtype=dtype) for a in base)
    alternatives = {edge: xp.asarray(alternatives[edge], dtype=dtype) for edge in edges}
    banks = {edge: a.reshape(g * k, k).T.copy() for edge, a in alternatives.items()}
    null = xp.zeros(len(labels), dtype=xp.float64)
    single = {i: xp.zeros((g, len(labels)), dtype=xp.float64) for i in edges}
    double = {p: xp.zeros((g, g, len(labels)), dtype=xp.float64) for p in pairs}
    excluded_null = xp.zeros((), dtype=xp.float64)
    excluded_single = {i: xp.zeros(g, dtype=xp.float64) for i in edges}
    excluded_double = {p: xp.zeros((g, g), dtype=xp.float64) for p in pairs}

    def normalize(a, track_scale=True):
        scale = a.sum(axis=-1)
        normalized = a / xp.where(scale > 0, scale, 1)[..., None]
        return (normalized, xp.log(scale)) if track_scale else normalized

    def product_of(arrays):
        # Out-of-place so retention-stacked and shared messages broadcast;
        # the multiplication order matches the in-place loop.
        value = arrays[0].copy()
        for other in arrays[1:]:
            value = value * other
        return value

    batches = range(0, len(augmented), batch)
    for done, start in enumerate(batches, 1):
        end = min(start + batch, len(augmented))
        rows = end - start
        obs = min(end, n) - min(start, n)
        y = xp.asarray(augmented[start:end])
        membership = xp.asarray(np.eye(len(labels))[group_index[start:start + obs]].T.copy())
        inside = []
        contribution = []
        log_scales = []
        for u, children in enumerate(tree.children):
            if children:
                value = product_of([contribution[child] for child in children])
            else:
                value = ((y[:, u, None] == xp.arange(k)) | (y[:, u, None] == -1)).astype(dtype)
            message, scale = normalize(value)
            inside.append(message)
            log_scales.append(scale)
            if u < tree.root:
                contribution.append(message @ transition[u].T)
        root_log = xp.log(inside[tree.root] @ prior)
        baseline = xp.stack(log_scales).sum(axis=0, dtype=xp.float64) + root_log

        def project(u, messages):
            out = messages[u] @ banks[u]
            return out.reshape(out.shape[:-1] + (g, k))

        projected = {u: project(u, inside) for u in edges}

        def local_ratio(context, bank, below):
            """log(context . bank_r) - log(context . below) for each retention r."""
            if kernel is None:
                new = xp.matmul(bank, context[..., :, None])[..., 0]
                old = (context * below).sum(axis=-1)
                return xp.log(new) - xp.log(old)[..., None]
            lead = np.broadcast_shapes(context.shape[:-1], bank.shape[:-2], below.shape[:-1])
            flat = int(np.prod(lead))
            ratio = xp.empty(lead + (g,), dtype=xp.float32)
            threads = 128
            blocks = (flat * g * 32 + threads - 1) // threads
            kernel((blocks,), (threads,), (
                xp.ascontiguousarray(xp.broadcast_to(context, lead + (k,))),
                xp.ascontiguousarray(xp.broadcast_to(bank, lead + (g, k))),
                xp.ascontiguousarray(xp.broadcast_to(below, lead + (k,))),
                ratio, np.int32(flat), np.int32(g), np.int32(k),
            ))
            return ratio

        def all_second(messages, down, edge_transition, targets, unchanged):
            wanted = set(targets)
            stack = [(tree.root, xp.broadcast_to(prior, (rows, k)))]
            while stack:
                u, upper = stack.pop()
                for child in tree.children[u]:
                    if not tree.children[child]:
                        continue
                    context = product_of([upper] + [down[s] for s in tree.children[u] if s != child])
                    context = normalize(context, track_scale=False)
                    if child in wanted:
                        bank = project(child, messages) if child not in unchanged else projected[child]
                        yield child, local_ratio(context, bank, down[child])
                    if any(tree.children[gchild] for gchild in tree.children[child]):
                        stack.append((child, normalize(context @ edge_transition[child], track_scale=False)))

        def accumulate(score, excluded, ll):
            # Keep GPU matrix products in the chosen precision but accumulate
            # group sums in FP64, including the observed-count conditioning.
            if obs:
                score += (membership @ ll[:obs].astype(xp.float64)).T
            if obs < rows:
                excluded += xp.exp(ll[obs:]).sum(axis=0, dtype=xp.float64)

        def accumulate_stacked(a, b, reverse, ll):
            # ll[j, family, r]: first-event retention j, second-event retention r.
            if reverse:
                score, excluded, order = double[b, a], excluded_double[b, a], (2, 0, 1)
            else:
                score, excluded, order = double[a, b], excluded_double[a, b], (0, 2, 1)
            if obs:
                score += xp.matmul(membership, ll[:, :obs].astype(xp.float64)).transpose(order)
            if obs < rows:
                tail = xp.exp(ll[:, obs:]).sum(axis=1, dtype=xp.float64)
                excluded += tail.T if reverse else tail

        accumulate(null[None, :], excluded_null.reshape(1), baseline[:, None])
        for u, ratio in all_second(inside, contribution, transition, edges, set(edges)):
            accumulate(single[u], excluded_single[u], baseline[:, None] + ratio)

        def insert_first(a, first_transition, first_down):
            changed = inside.copy()
            down = contribution.copy()
            edge_transition = list(transition)
            edge_transition[a] = first_transition
            down[a] = first_down
            changed_nodes = set()
            delta = 0
            u = a
            while u != tree.root:
                u = parents[u]
                changed[u], scale = normalize(product_of([down[c] for c in tree.children[u]]))
                changed_nodes.add(u)
                delta = delta + (scale - log_scales[u]).astype(xp.float64)
                if u != tree.root:
                    down[u] = changed[u] @ transition[u].T
            anchored = baseline + delta + xp.log(changed[tree.root] @ prior) - root_log
            return changed, down, edge_transition, changed_nodes, anchored

        for a, targets in partners.items():
            if not targets:
                continue
            second_edges = [b for b, _ in targets]
            reverse_key = {b: reverse for b, reverse in targets}
            if stacked:
                changed, down, edge_transition, changed_nodes, anchored = insert_first(
                    a, alternatives[a], xp.moveaxis(projected[a], -2, 0))
                for b, ratio in all_second(changed, down, edge_transition, second_edges,
                                           set(edges) - changed_nodes):
                    accumulate_stacked(a, b, reverse_key[b], anchored[..., None] + ratio)
                continue
            for j in range(g):
                changed, down, edge_transition, changed_nodes, anchored = insert_first(
                    a, alternatives[a][j], projected[a][:, j, :])
                for b, ratio in all_second(changed, down, edge_transition, second_edges,
                                           set(edges) - changed_nodes):
                    if reverse_key[b]:
                        score, excluded = double[b, a][:, j, :], excluded_double[b, a][:, j]
                    else:
                        score, excluded = double[a, b][j], excluded_double[a, b][j]
                    accumulate(score, excluded, anchored[:, None] + ratio)
        if progress is not None:
            progress(done, len(batches))

    def to_cpu(a):
        return a if xp is np else a.get()

    def condition(score, bad):
        score = to_cpu(score)
        bad = to_cpu(bad)
        if np.any((bad < 0) | (bad >= 1)) or not np.all(np.isfinite(score)):
            raise ValueError("Nonfinite score or invalid excluded mass. Check precision and state space.")
        return score - np.log1p(-bad)[..., None] * sizes

    return labels, condition(null, excluded_null), {
        u: condition(single[u], excluded_single[u]) for u in edges
    }, {p: condition(double[p], excluded_double[p]) for p in pairs}


def chromosome_holdouts(labels, single, double, focal, fixed_sigma):
    """Refit within an anchored chromosome subset with each test block absent."""
    labels = np.asarray(labels)
    selected = labels != "unanchored"
    if selected.sum() < 2:
        return []
    rho, core, sigma = (focal[name] for name in ("rho", "core", "sigma"))
    if fixed_sigma:
        rho_models = {pair: arr for pair, arr in double.items() if rho in pair and core not in pair}
        core_models = {pair: arr for pair, arr in double.items() if core in pair and rho not in pair}
    else:
        rho_key, core_key = tuple(sorted((rho, sigma))), tuple(sorted((core, sigma)))
        rho_models = {rho_key: double[rho_key]}
        core_models = {core_key: double[core_key]}
    rows = []
    for heldout in np.flatnonzero(selected):
        train = selected.copy()
        train[heldout] = False

        def best(candidates):
            choices = []
            for key, arr in candidates.items():
                train_scores = arr[..., train].sum(axis=-1)
                retention = np.unravel_index(np.argmax(train_scores), train_scores.shape)
                choices.append((float(train_scores[retention]), key, float(arr[(*retention, heldout)])))
            return max(choices)

        top_single = best(single)
        top_pair = best(double)
        left = best(rho_models)
        right = best(core_models)
        rows.append({
            "block": str(labels[heldout]),
            "train_best_single_edge": top_single[1],
            "train_best_pair_edges": top_pair[1],
            "test_pair_minus_single": top_pair[2] - top_single[2],
            "test_rho_minus_core_given_sigma": left[2] - right[2],
        })
    return rows


def load_counts(path, taxa, bridge=None):
    anchors = {}
    if bridge is not None:
        with bridge.open(newline="") as handle:
            anchors = {r["family"]: r["rice_chromosome"] for r in csv.DictReader(handle, delimiter="\t")}
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    counts = np.asarray([[int(row[t]) for t in taxa] for row in rows])
    groups = np.asarray([anchors.get(row["Family ID"], "unanchored") for row in rows])
    return counts, groups


def focal_edges(tree):
    tips = descendant_tips(tree)
    return {"rho": mrca(tips, "Stre_angu", "Oryz_sati"),
            "core": mrca(tips, "Erag_tef", "Oryz_sati"),
            "sigma": mrca(tips, "Typh_lati", "Oryz_sati")}


def rate_matrices(tree, states, birth, death, retention, focal, *, fixed_sigma_retention=None,
                  sigma_triplication=False):
    """Background and one-event transitions for one turnover pair."""
    base, alternatives = transitions(tree, states, birth, death, retention)
    sigma = focal["sigma"]
    if fixed_sigma_retention is not None:
        _, inserted = transitions(tree, states, birth, death, (fixed_sigma_retention,), extra_copies=2)
        base = base[:sigma] + (inserted[sigma][0],) + base[sigma + 1:]
    elif sigma_triplication:
        _, triplication = transitions(tree, states, birth, death, retention, extra_copies=2)
        alternatives = alternatives[:sigma] + (triplication[sigma],) + alternatives[sigma + 1:]
    return base, alternatives


def assay_matrices(tree, base, alternatives, assay, calibration):
    """Compose the Streptochaeta spicata recovery profile of one assay."""
    if assay == "complete":
        return base, alternatives
    profile = calibration[assay]["correlated_detection"]
    i = tree.tip_names.index("Stre_spic")
    p, r = np.ones(len(tree.tip_names)), np.zeros(len(tree.tip_names))
    p[i], r[i] = profile["p"], profile["correlation"]
    return with_tip_detection(tree, base, alternatives, p, r)


def root_prior(root, states):
    prior = np.r_[0., (1 - root) ** np.arange(states - 1)]
    return prior / prior.sum()


def setting_record(names, null, single, double, focal, fixed_sigma, *, profiles=False):
    """Summaries of one completed setting, as stored in the checkpoints."""
    single_best = {u: float(score.sum(axis=-1).max()) for u, score in single.items()}
    pair_best = {pair: float(score.sum(axis=-1).max()) for pair, score in double.items()}
    best_single = max(single_best, key=single_best.get)
    best_pair = max(pair_best, key=pair_best.get)
    rho, core, sigma = focal["rho"], focal["core"], focal["sigma"]
    if fixed_sigma:
        contrast = (
            max(score for pair, score in pair_best.items() if rho in pair and core not in pair)
            - max(score for pair, score in pair_best.items() if core in pair and rho not in pair)
        )
    else:
        contrast = pair_best[tuple(sorted((rho, sigma)))] - pair_best[tuple(sorted((core, sigma)))]
    record = {"null": float(null.sum()),
              "single": {str(u): score for u, score in single_best.items()},
              "best_partners": {name: max((v for (a, b), v in pair_best.items() if u in (a, b)), default=None)
                                for name, u in focal.items()},
              "best_single_edge": best_single, "best_pair_edges": best_pair,
              "best_pair_gain_over_single": pair_best[best_pair] - single_best[best_single],
              "rho_minus_core_single": single_best[focal["rho"]] - single_best[focal["core"]],
              "rho_minus_core_given_sigma": contrast,
              "anchored_leave_one_chromosome_out": chromosome_holdouts(names, single, double, focal, fixed_sigma),
              "top_pairs": [{"edges": pair, "score": pair_best[pair]}
                            for pair in sorted(pair_best, key=pair_best.get, reverse=True)[:10]]}
    if profiles:
        # Small complete profiles for later analysis without rescoring:
        # every edge by retention, and every pair at its best retentions.
        record["single_by_retention"] = {str(u): score.sum(axis=-1).tolist() for u, score in single.items()}
        record["pair_best"] = [[a, b, pair_best[a, b]] for a, b in double]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--anchored-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--precision", choices=["float32", "float64"], default="float64")
    parser.add_argument("--sigma-triplication", action="store_true")
    parser.add_argument("--fixed-sigma-retention", type=float)
    parser.add_argument("--anchors", choices=["all", "focal", "sigma"], default="all")
    parser.add_argument("--retention", type=float, nargs="+", default=[.01, .04, .10, .22, .40, .65])
    parser.add_argument("--birth", type=float, nargs="+", default=[.0033335100774469903])
    parser.add_argument("--death", type=float, nargs="+", default=[.009435645663908337])
    parser.add_argument("--root", type=float, nargs="+", default=[1 - np.exp(-.5)])
    parser.add_argument("--assay", nargs="+", choices=["complete", "permissive", "primary", "strict"], default=["primary"])
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--fused", action="store_true", help="Fuse the FP32 local branch contractions on CUDA")
    parser.add_argument("--states", type=int, default=64)
    args = parser.parse_args()
    if any(not 0 <= q < 1 for q in args.retention) or any(not 0 < p < 1 for p in args.root):
        parser.error("Require retentions in [0,1) and root probabilities in (0,1)")
    if args.device == "cuda":
        import cupy as xp
        device = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    else:
        xp = np
        device = "CPU"
    if args.fixed_sigma_retention is not None and not 0 <= args.fixed_sigma_retention < 1:
        parser.error("Fixed sigma retention must be in [0,1)")
    if args.fixed_sigma_retention is not None and args.anchors == "sigma":
        parser.error("Use --anchors all or focal for a fixed sigma event")
    tree = read_tree(args.tree)
    values, groups = load_counts(args.counts, tree.tip_names, args.bridge)
    if args.anchored_only:
        keep = groups != "unanchored"
        if not keep.any():
            parser.error("Expected an anchored panel with --bridge")
        values, groups = values[keep], groups[keep]
    focal = focal_edges(tree)
    anchors = {"all": None, "focal": tuple(focal.values()), "sigma": (focal["sigma"],)}[args.anchors]
    fixed_sigma = args.fixed_sigma_retention is not None
    sigma = focal["sigma"]
    if fixed_sigma and anchors is not None:
        anchors = tuple(a for a in anchors if a != sigma)
    calibration = json.loads(args.calibration.read_text())["profiles"]
    execution_options = {"out", "resume", "batch", "fused", "device"}
    run_definition = {key: value for key, value in vars(args).items() if key not in execution_options}
    run_definition = json.loads(json.dumps(run_definition, default=str))
    deltas = []
    earlier_s = 0.
    if args.resume and args.out.exists():
        checkpoint = json.loads(args.out.read_text())
        previous_definition = checkpoint.get("run_definition", {})
        previous_model = {key: value for key, value in previous_definition.items() if key not in execution_options}
        if previous_model != run_definition:
            parser.error("Checkpoint model settings or precision differ from the requested run")
        deltas = checkpoint["grid"]
        for record in deltas:
            record.setdefault("device", checkpoint.get("device"))
            record.setdefault("batch", previous_definition.get("batch"))
            record.setdefault("fused", previous_definition.get("fused", False))
        earlier_s = checkpoint["total_wall_s"]
    finished = {(r["birth"], r["death"], r["assay"], r["root"]) for r in deltas}
    total_started = perf_counter()
    for birth, death in product(args.birth, args.death):
        base, alternatives = rate_matrices(
            tree, args.states, birth, death, args.retention, focal,
            fixed_sigma_retention=args.fixed_sigma_retention, sigma_triplication=args.sigma_triplication)
        for assay in args.assay:
            b, alt = assay_matrices(tree, base, alternatives, assay, calibration)
            for root in args.root:
                if (birth, death, assay, root) in finished:
                    continue
                prior = root_prior(root, args.states)
                started = perf_counter()
                names, null, single, double = scan_pairs(
                    tree, values, prior, b, alt, xp=xp, batch=args.batch,
                    dtype=args.precision, anchors=anchors, groups=groups,
                    exclude=(sigma,) if fixed_sigma else (), fused=args.fused,
                )
                record = {"birth": birth, "death": death, "root": root, "assay": assay,
                          "wall_s": perf_counter() - started, "device": device,
                          "batch": args.batch, "fused": args.fused,
                          **setting_record(names, null, single, double, focal, fixed_sigma)}
                deltas.append(record)
                metadata = {"device": device, "precision": args.precision, "families": len(values),
                            "devices": sorted({r["device"] for r in deltas if r["device"] is not None}),
                            "taxa": len(tree.tip_names), "states": args.states,
                            "blocks": dict(zip(map(str, names), map(int, np.unique(groups, return_counts=True)[1]))),
                            "anchors": args.anchors, "retention_grid": args.retention,
                            "sigma_ploidy": 3 if args.sigma_triplication or fixed_sigma else 2,
                            "fixed_sigma_retention": args.fixed_sigma_retention,
                            "single_edges": len(single), "edge_pairs": len(double),
                            "pair_family_grid_scores_completed": len(values) * len(double) * len(args.retention)**2 * len(deltas),
                            "focal_edges": focal, "labels": dict(enumerate(tree.label)),
                            "total_wall_s": earlier_s + perf_counter() - total_started,
                            "run_definition": run_definition, "grid": deltas}
                temporary = args.out.with_suffix(".tmp")
                temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                temporary.replace(args.out)
                print(device, assay, birth, death, root, len(double), record["best_single_edge"], record["best_pair_edges"],
                      record["rho_minus_core_given_sigma"], record["wall_s"], flush=True)


if __name__ == "__main__":
    main()
