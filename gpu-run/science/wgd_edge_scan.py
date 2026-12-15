"""Likelihoods for single-edge whole-genome duplications by two tree passes."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import expm
from scipy.stats import betabinom, binom


@dataclass(frozen=True)
class Tree:
    children: tuple
    length: tuple
    tip_names: tuple
    label: tuple

    @property
    def root(self):
        return len(self.children) - 1


def balanced_tree(n, seed=41):
    if n < 2 or n & (n - 1):
        raise ValueError("Expected a power-of-two number of tips")
    rng = np.random.default_rng(seed)
    names = tuple(f"tip_{i}" for i in range(n))
    children = [()] * n
    level = list(range(n))
    while len(level) > 1:
        parents = []
        for left, right in zip(level[::2], level[1::2]):
            parents.append(len(children))
            children.append((left, right))
        level = parents
    length = tuple(rng.choice([0.2, 0.3, 0.5, 0.7, 1.0], len(children) - 1)) + (0.0,)
    labels = names + tuple(f"node_{i}" for i in range(n, len(children)))
    return Tree(tuple(children), length, names, labels)


def read_tree(path):
    from Bio import Phylo
    tree = Phylo.read(path, "newick")
    tips = tree.get_terminals()
    if any(not c.name for c in tips) or len({c.name for c in tips}) != len(tips):
        raise ValueError("The tree needs uniquely named tips")
    nodes = tips + [c for c in tree.find_clades(order="postorder") if not c.is_terminal()]
    index = {c: i for i, c in enumerate(nodes)}
    labels = []
    for i, node in enumerate(nodes):
        if any(index[child] >= i for child in node.clades):
            raise ValueError("Tree is not in postorder")
        labels.append(node.name or f"MRCA({','.join(sorted(t.name for t in node.get_terminals()))})")

    def edge_length(node):
        if node is tree.root:
            return 0.0
        if node.branch_length is None or not np.isfinite(node.branch_length) or node.branch_length < 0:
            raise ValueError("Missing, non-finite or negative edge length")
        return float(node.branch_length)

    return Tree(tuple(tuple(index[c] for c in n.clades) for n in nodes),
                tuple(edge_length(n) for n in nodes), tuple(t.name for t in tips), tuple(labels))


def transitions(tree, states, birth, death, retentions, *, extra_copies=1):
    if states < 2 or min(birth, death) < 0:
        raise ValueError("Invalid chain size or rate")
    if extra_copies not in (1, 2):
        raise ValueError("Use duplication or triplication")
    n = np.arange(states, dtype=np.float64)
    generator = np.diag(-(birth + death) * n)
    generator += np.diag(birth * n[:-1], 1)
    generator += np.diag(death * n[1:], -1)
    retention_matrices = []
    for retention in retentions:
        if not 0 <= retention <= 1:
            raise ValueError("Retention must be in [0, 1]")
        matrix = np.zeros((states, states))
        for before in range(states):
            available = extra_copies * before
            for extra in range(min(available, states - 1 - before) + 1):
                matrix[before, before + extra] = (
                    math.comb(available, extra) * retention**extra * (1 - retention)**(available - extra)
                )
        retention_matrices.append(matrix)
    cache = {}
    for time in dict.fromkeys(tree.length[:-1]):
        half = expm(generator * (time / 2))
        cache[time] = (np.maximum(half @ half, 0),
                       tuple(np.maximum(half @ r @ half, 0) for r in retention_matrices))
    base, alternatives = zip(*(cache[t] for t in tree.length[:-1]))
    return base, alternatives


def with_tip_detection(tree, base, alternatives, detection, correlation=None):
    """Compose tip transitions with binomial or beta-binomial copy detection."""
    detection = np.asarray(detection, dtype=np.float64)
    if (detection.shape != (len(tree.tip_names),) or not np.isfinite(detection).all()
            or np.any((detection <= 0) | (detection > 1))):
        raise ValueError("Need one detection probability in (0, 1] per tip")
    corr = np.zeros_like(detection) if correlation is None else np.asarray(correlation, dtype=np.float64)
    if (corr.shape != detection.shape or not np.isfinite(corr).all()
            or np.any((corr < 0) | (corr >= 1))):
        raise ValueError("Need one within-family detection correlation in [0, 1) per tip")
    sizes = np.arange(base[0].shape[0])
    adjusted_base = list(base)
    adjusted_alternatives = list(alternatives)
    emissions = {}
    for tip, (probability, dependence) in enumerate(zip(detection, corr)):
        if probability == 1:
            continue
        key = (probability, dependence)
        if key not in emissions:
            if dependence == 0:
                emissions[key] = binom.pmf(sizes[None, :], sizes[:, None], probability)
            else:
                concentration = 1 / dependence - 1
                emissions[key] = betabinom.pmf(
                    sizes[None, :], sizes[:, None], probability * concentration,
                    (1 - probability) * concentration,
                )
        emission = emissions[key]
        adjusted_base[tip] = base[tip] @ emission
        adjusted_alternatives[tip] = tuple(matrix @ emission for matrix in alternatives[tip])
    return tuple(adjusted_base), tuple(adjusted_alternatives)


def normalized(values):
    scale = values.sum(axis=1)
    return values / np.where(scale > 0, scale, 1.0)[:, None], scale


def log_probabilities(tree, counts, prior, base, replace=None):
    """Complete postorder reference. The optional edge overrides one transition."""
    states = len(prior)
    messages = [None] * len(tree.children)
    log_scale = np.zeros(len(counts))
    for node, children in enumerate(tree.children):
        if not children:
            values = (counts[:, node, None] == np.arange(states)).astype(np.float64)
            values[counts[:, node] == -1] = 1
        else:
            values = np.ones((len(counts), states))
            for child in children:
                matrix = replace[1] if replace is not None and replace[0] == child else base[child]
                values *= messages[child] @ matrix.T
                messages[child] = None
        messages[node], scale = normalized(values)
        with np.errstate(divide="ignore"):
            log_scale += np.log(scale)
    with np.errstate(divide="ignore"):
        return log_scale + np.log(messages[tree.root] @ prior)


def loss_from_prob(prob):
    with np.errstate(divide="ignore"):
        return np.log1p(-prob)


def add_ascertainment(tree, counts, mode):
    if counts.ndim != 2 or counts.shape[1] != len(tree.tip_names) or len(counts) == 0:
        raise ValueError("Expected a nonempty family-by-tip matrix")
    if np.any(counts < -1):
        raise ValueError("Expected counts or -1 for unknown tips")
    if mode == "none":
        return counts
    if mode != "two_or_more":
        raise ValueError("Unknown ascertainment")
    if np.any(counts < 0) or np.any(counts.sum(axis=1) < 2):
        raise ValueError("Conditioning requires complete data with at least two copies")
    excluded = np.vstack((np.zeros((1, len(tree.tip_names)), dtype=counts.dtype), np.eye(len(tree.tip_names), dtype=counts.dtype)))
    return np.vstack((counts, excluded))


def family_weights(counts, weights):
    if weights is None:
        return np.ones(len(counts))
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(counts),) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Need one positive weight per count pattern")
    return weights


def adjusted(logp, weights, mode):
    n = len(weights)
    value = weights @ logp[:n]
    if mode == "two_or_more":
        value -= weights.sum() * loss_from_prob(np.exp(logp[n:]).sum())
    return value


def full_scan(tree, counts, prior, base, alternatives, cases, mode, weights=None, batch=1024):
    augmented = add_ascertainment(tree, counts, mode)
    weights = family_weights(counts, weights)

    def score(replace=None):
        logp = np.concatenate([
            log_probabilities(tree, augmented[start:start + batch], prior, base, replace)
            for start in range(0, len(augmented), batch)
        ])
        return adjusted(logp, weights, mode)

    null = score()
    return null, {key: score((key[0], alternatives[key[0]][key[1]])) - null for key in cases}


def cached_messages(tree, counts, prior, base):
    states = len(prior)
    inside = [None] * len(tree.children)
    contributions = [None] * tree.root
    node_logs = [None] * len(tree.children)
    log_scale = np.zeros(len(counts))
    for node, children in enumerate(tree.children):
        if children:
            values = np.ones((len(counts), states))
            for child in children:
                values *= contributions[child]
        else:
            values = (counts[:, node, None] == np.arange(states)).astype(np.float64)
            values[counts[:, node] == -1] = 1
        inside[node], scale = normalized(values)
        with np.errstate(divide="ignore"):
            node_logs[node] = np.log(scale)
        log_scale += node_logs[node]
        if node != tree.root:
            contributions[node] = inside[node] @ base[node].T
    with np.errstate(divide="ignore"):
        ref = log_scale + np.log(inside[tree.root] @ prior)
    if not np.isfinite(ref).all():
        raise ValueError("A family has zero baseline probability. Check rates and tree lengths.")
    return inside, contributions, node_logs, ref


def edge_ratios(tree, counts, prior, base, alternatives, internal_only):
    """Log odds relative to the baseline, per candidate and per family."""
    states = len(prior)
    inside, contributions, _, ref = cached_messages(tree, counts, prior, base)
    stack = [(tree.root, np.broadcast_to(prior, (len(counts), states)))]
    while stack:
        parent, upstream = stack.pop()
        for child in tree.children[parent]:
            if internal_only and not tree.children[child]:
                continue
            context = upstream.copy()
            for sibling in tree.children[parent]:
                if sibling != child:
                    context *= contributions[sibling]
            context, _ = normalized(context)
            denominator = np.einsum("ij,ij->i", context, contributions[child])
            for j, matrix in enumerate(alternatives[child]):
                numerator = np.einsum("ij,ij->i", context, inside[child] @ matrix.T)
                with np.errstate(divide="ignore"):
                    yield ref, (child, j), np.log(numerator) - np.log(denominator)
            if tree.children[child]:
                stack.append((child, normalized(context @ base[child])[0]))


def scan(tree, counts, prior, base, alternatives, batch=256, mode="none", weights=None,
         *, internal_only=False, bootstrap=None):
    """Return the null score, edge gains and optional family-bootstrap gains."""
    if batch < 1 or counts.max() >= len(prior):
        raise ValueError("Invalid batch or insufficient copy states")
    augmented = add_ascertainment(tree, counts, mode)
    n = len(counts)
    weights = family_weights(counts, weights)
    if internal_only and not any(tree.children[:tree.root]):
        raise ValueError("No internal branches to evaluate")
    baseline_sum = 0.0
    excluded_null = 0.0
    delta = np.zeros((tree.root, len(alternatives[0])))
    excluded_alt = np.zeros_like(delta)
    bootstrap_delta = None
    if bootstrap is not None:
        bootstrap = np.asarray(bootstrap)
        if (bootstrap.ndim != 2 or bootstrap.shape[1] != n
                or not np.isfinite(bootstrap).all() or (bootstrap < 0).any()):
            raise ValueError("Need one bootstrap multiplicity per replicate and count pattern")
        bootstrap_delta = np.zeros((len(bootstrap), *delta.shape))
    for start in range(0, len(augmented), batch):
        end = min(start + batch, len(augmented))
        obs = max(0, min(end, n) - start)
        block = np.zeros((obs, *delta.shape)) if bootstrap is not None and obs else None
        first = True
        for ref, key, ratio in edge_ratios(tree, augmented[start:end], prior, base, alternatives, internal_only):
            if first:
                first = False
                baseline_sum += weights[start:start + obs] @ ref[:obs]
                if mode == "two_or_more":
                    excluded_null += np.exp(ref[obs:]).sum()
            delta[key] += weights[start:start + obs] @ ratio[:obs]
            if mode == "two_or_more":
                excluded_alt[key] += np.exp(ref[obs:] + ratio[obs:]).sum()
            if block is not None:
                block[:, key[0], key[1]] = ratio[:obs]
        if block is not None:
            multiplicity = bootstrap[:, start:start + obs].astype(np.float64, copy=False)
            block = block.reshape(obs, delta.size)
            impossible = np.isneginf(block)
            if impossible.any():
                block[impossible] = 0
            contribution = multiplicity @ block
            if impossible.any():
                contribution[multiplicity @ impossible > 0] = -np.inf
            bootstrap_delta += contribution.reshape(bootstrap_delta.shape)
    if mode == "two_or_more":
        correction = loss_from_prob(excluded_null)
        baseline_sum -= weights.sum() * correction
        edge_correction = loss_from_prob(excluded_alt) - correction
        delta -= weights.sum() * edge_correction
        if bootstrap_delta is not None:
            bootstrap_delta -= bootstrap.sum(axis=1)[:, None, None] * edge_correction
    if internal_only:
        terminal = [node for node in range(tree.root) if not tree.children[node]]
        delta[terminal] = np.nan
        if bootstrap_delta is not None:
            bootstrap_delta[:, terminal] = np.nan
    return baseline_sum, delta, bootstrap_delta


def scan_block_scores(tree, counts, prior, base, alternatives, blocks, batch=256,
                      mode="none", internal_only=True, *, return_null=False):
    """Collapse per-family log ratios by block before applying any resample weights."""
    labels, inverse = np.unique(blocks, return_inverse=True)
    if inverse.shape != (len(counts),) or batch < 1 or counts.max() >= len(prior):
        raise ValueError("Need one block per row, valid batch size and enough copy states")
    augmented = add_ascertainment(tree, counts, mode)
    cases = tuple((edge, j) for edge in range(tree.root)
                  if not internal_only or tree.children[edge]
                  for j in range(len(alternatives[edge])))
    columns = {case: i for i, case in enumerate(cases)}
    sizes = np.bincount(inverse)
    block_scores = np.zeros((len(labels), len(cases)))
    null_scores = np.zeros(len(labels))
    excluded_null = 0.0
    excluded_alt = np.zeros(len(cases))
    total = len(counts)
    for start in range(0, len(augmented), batch):
        end = min(start + batch, len(augmented))
        observed = max(0, min(end, total) - start)
        batch_blocks = inverse[start:start + observed]
        for i, (ref, case, ratio) in enumerate(
            edge_ratios(tree, augmented[start:end], prior, base, alternatives, internal_only)
        ):
            column = columns[case]
            if observed:
                block_scores[:, column] += np.bincount(batch_blocks, ratio[:observed], minlength=len(labels))
                if i == 0 and return_null:
                    null_scores += np.bincount(batch_blocks, ref[:observed], minlength=len(labels))
            if mode == "two_or_more" and end > total:
                if i == 0:
                    excluded_null += np.exp(ref[observed:]).sum()
                excluded_alt[column] += np.exp(ref[observed:] + ratio[observed:]).sum()
    if mode == "two_or_more":
        block_scores -= sizes[:, None] * (loss_from_prob(excluded_alt) - loss_from_prob(excluded_null))
        null_scores -= sizes * loss_from_prob(excluded_null)
    if return_null:
        return labels, cases, block_scores, null_scores
    return labels, cases, block_scores


def path_scan(tree, counts, prior, base, alternatives, cases, batch=256, mode="none", weights=None):
    """Reference using one cached inside pass and one path update per candidate."""
    augmented = add_ascertainment(tree, counts, mode)
    parents = {child: parent for parent, children in enumerate(tree.children) for child in children}
    n = len(counts)
    weights = family_weights(counts, weights)
    null = excluded_null = 0.0
    delta = {key: 0.0 for key in cases}
    excluded_alt = dict(delta)
    for start in range(0, len(augmented), batch):
        end = min(start + batch, len(augmented))
        obs = max(0, min(end, n) - start)
        inside, messages, node_logs, ref = cached_messages(tree, augmented[start:end], prior, base)
        null += weights[start:start + obs] @ ref[:obs]
        excluded_null += np.exp(ref[obs:]).sum()
        for key in cases:
            edge, idx = key
            node = edge
            value = inside[node] @ alternatives[node][idx].T
            ratio = np.zeros(len(value))
            while node != tree.root:
                parent = parents[node]
                for sibling in tree.children[parent]:
                    if sibling != node:
                        value *= messages[sibling]
                value, normalizer = normalized(value)
                with np.errstate(divide="ignore"):
                    ratio += np.log(normalizer) - node_logs[parent]
                node = parent
                if node != tree.root:
                    value = value @ base[node].T
            with np.errstate(divide="ignore"):
                ratio += np.log(value @ prior) - np.log(inside[tree.root] @ prior)
            delta[key] += weights[start:start + obs] @ ratio[:obs]
            excluded_alt[key] += np.exp(ref[obs:] + ratio[obs:]).sum()
    if mode == "two_or_more":
        correction = loss_from_prob(excluded_null)
        null -= weights.sum() * correction
        for key in cases:
            delta[key] -= weights.sum() * (loss_from_prob(excluded_alt[key]) - correction)
    return null, delta
