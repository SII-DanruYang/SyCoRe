"""Audit archived transcript recovery against a later same-species genome."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def protein_id(name, suffix):
    return name.removesuffix(suffix)


def unique_hits(path, suffix, identity, query_coverage, target_coverage, margin=0.98):
    hits = defaultdict(dict)
    weaker = defaultdict(dict)
    with path.open() as handle:
        for line in handle:
            query, target, pident, alen, _, _, qcov, tcov, _, bits = line.rstrip().split("\t")
            if float(alen) < 150:
                continue
            target = protein_id(target, suffix)
            bit = float(bits)
            candidates = weaker[query]
            candidates[target] = max(candidates.get(target, 0), bit)
            if float(pident) >= identity and float(qcov) >= query_coverage and float(tcov) >= target_coverage:
                good = hits[query]
                good[target] = max(good.get(target, 0), bit)
    selected = {}
    ambiguous = 0
    for query, candidates in hits.items():
        target, score = max(candidates.items(), key=lambda pair: pair[1])
        alternative = max((s for t, s in weaker[query].items() if t != target), default=0)
        if alternative >= score * margin:
            ambiguous += 1
        else:
            selected[query] = target
    return selected, {"passing_queries": len(hits), "ambiguous_queries": ambiguous, "unique_queries": len(selected)}


def reference_pillars(path, suffix_bed):
    with gzip.open(suffix_bed, "rt") as genepos:
        chrom = {protein_id(gene, "_stSp"): seq for seq, _, _, gene, _ in
                 (row.rstrip().split("\t") for row in genepos)}
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for number, row in enumerate(book.active.values, start=1):
            if number < 3:
                continue
            rice = tuple(x for x in row[0:2] if x and x != "NONE")
            spic = tuple(x for x in row[6:8] if x and x != "NONE")
            confidence = max(x for x in row[8:24] if isinstance(x, (float, int)))
            if spic:
                yield number, rice, spic, tuple(chrom[x] for x in spic), confidence
    finally:
        book.close()


def block_interval(recovered, trials, groups, seed=337, replicates=4096):
    blocks, indices = np.unique(groups, return_inverse=True)
    hit = np.bincount(indices, weights=recovered)
    total = np.bincount(indices, weights=trials)
    weights = np.random.default_rng(seed).multinomial(len(blocks), [1 / len(blocks)] * len(blocks), size=replicates)
    rates = (weights @ hit) / (weights @ total)
    return {"blocks": len(blocks), "interval": [float(x) for x in np.quantile(rates, [0.025, 0.975])]}


def stratify(rows, observed, n):
    # Assign by a deterministic reference chromosome without selecting on recovery.
    subset = [r for r in rows if len(r[2]) == n]
    outcomes = [sum(g in observed for g in r[2]) for r in subset]
    trials = [n] * len(subset)
    groups = [sorted(r[3])[0] for r in subset]
    rate = float(sum(outcomes) / sum(trials))
    counts = np.bincount(outcomes, minlength=n + 1).tolist()
    result = {"pillars": len(subset), "copies": sum(trials), "recovered": sum(outcomes),
              "recovery_probability": rate, "observed_copies_by_pillar": counts,
              "expected_by_independent_thinning": (
                  [len(subset)*(1-rate)**2, len(subset)*2*rate*(1-rate), len(subset)*rate**2] if n==2 else None),
              "representative_chromosome_resample": block_interval(outcomes, trials, groups)}
    result["delete_every_pillar_touching_chromosome"] = {
        chrom: (sum(o for row, o in zip(subset, outcomes) if chrom not in row[3]) /
                (n*sum(chrom not in row[3] for row in subset)))
        for chrom in sorted({c for r in subset for c in r[3]})
    }
    return result


def pair_model_parameters(outcomes):
    """Fit a shared family detection probability with beta mixing."""
    rates = np.bincount(outcomes, minlength=3) / len(outcomes)
    p = (rates[1] + 2 * rates[2]) / 2
    variance = max(0.0, rates[2] - p * p)
    return float(p), float(variance / (p * (1 - p))) if 0 < p < 1 else 0.0


def pair_detection_cv(rows, observed):
    pairs = [row for row in rows if len(row[2]) == 2]
    outcomes = np.array([sum(g in observed for g in row[2]) for row in pairs])
    chromosomes = sorted({c for row in pairs for c in row[3]})
    profiles = {}
    for chromosome in chromosomes:
        test = np.array([chromosome in row[3] for row in pairs])
        p, corr = pair_model_parameters(outcomes[~test])
        independent = [(1-p)**2, 2*p*(1-p), p*p]
        covariance = corr * p * (1-p)
        correlated = [independent[0]+covariance, independent[1]-2*covariance, independent[2]+covariance]
        histogram = np.bincount(outcomes[test], minlength=3)
        l0, l1 = [float(histogram @ np.log(np.maximum(prob, 1e-12))) for prob in (independent,correlated)]
        profiles[chromosome] = {"training_pairs": int((~test).sum()), "heldout_pairs": int(test.sum()),
                                "p": p, "correlation": corr, "heldout_correlated_log_score_gain": l1-l0}
    p, corr = pair_model_parameters(outcomes)
    return {"p": p, "correlation": corr, "leave_one_chromosome_out": profiles,
            "leaveout_gains_positive": sum(r["heldout_correlated_log_score_gain"]>0 for r in profiles.values())}


def write_family_bridge(out, rows, rice_hits, transcript_hits, fam):
    rice_family = defaultdict(set)
    for query,gene in rice_hits.items():
        rice_family[gene].add(fam[query])
    per_family = defaultdict(list)
    for index,rice,spic,chrom,confidence in rows:
        hints = set().union(*(rice_family[g] for g in rice))
        if len(hints)==1:
            per_family[next(iter(hints))].append((index,rice,spic,chrom,confidence))
    ambiguous_bridge = sum(len(r) != 1 for r in per_family.values())
    out_rows = []
    for family, records in sorted(per_family.items()):
        if len(records)!=1:
            continue
        index,rice,spic,chrom,confidence = records[0]
        # Rice chromosome identifies the reference cluster regardless of Spicata detection.
        block = next((g[6:8] for g in rice if g.startswith("LOC_Os")), None)
        if block is None:
            continue
        out_rows.append((family, index, block, len(spic), sum(g in transcript_hits for g in spic), confidence))
    with out.open("w") as handle:
        w = csv.writer(handle, delimiter="\t", lineterminator="\n")
        w.writerow(("family", "pillar_excel_row", "rice_chromosome", "pillar_genomic_copies", "pillar_recovered_copies", "point_confidence"))
        w.writerows(out_rows)
    return {"uniquely_bridged_families": len(out_rows), "families_with_multiple_pillars_removed": ambiguous_bridge,
            "bridged_families_by_spicata_pillar_copies": dict(Counter(r[3] for r in out_rows))}


def genome_input_controls(data, identity, qcov, tcov):
    controls = {}
    workbook = load_workbook(data/"liu_pillars.xlsx", read_only=True, data_only=True)
    try:
        genes = [row[:4] for row in list(workbook.active.values)[2:]]
    finally:
        workbook.close()
    for name, file, suffix, start in (("rice","rice_map.tsv","_orSa",0),
                                      ("pharus","phar_map.tsv","_phLa",2)):
        if not (data/file).exists():
            continue
        selected, audit = unique_hits(data/file,suffix,identity,qcov,tcov)
        loci = set(selected.values())
        strata = {}
        for pair in (1,2):
            groups = [[g for g in row[start:start+2] if g and g!="NONE"] for row in genes]
            retained = [g for g in groups if len(g)==pair]
            recovered = sum(g in loci for pair_genes in retained for g in pair_genes)
            strata[pair] = {"pillars":len(retained),"copies":pair*len(retained),
                            "recovered":recovered,"fraction":recovered/(pair*len(retained))}
        controls[name] = {"alignment":audit,"strata":strata}
    return controls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("bridge",type=Path)
    a=p.parse_args()
    data=a.data
    rows=list(reference_pillars(data/"liu_pillars.xlsx",data/"spicata.bed.gz"))
    with (data/"old_family.tsv").open() as mapped:
        fam={r["sequence"]:r["family"] for r in csv.DictReader(mapped,delimiter="\t")}
    results={}
    for name,identity,qcov,tcov in (("permissive",90,.35,.20),("primary",95,.45,.30),("strict",98,.60,.40)):
        hit, audit=unique_hits(data/"spic_map.tsv","_stSp",identity,qcov,tcov)
        observed=set(hit.values())
        scenarios={str(cutoff): {str(n):stratify([r for r in rows if r[4]>=cutoff],observed,n) for n in (1,2)}
                   for cutoff in (0,0.978)}
        item={"alignment":audit,"distinct_detected_genome_loci":len(observed),"strata":scenarios,
              "correlated_detection":pair_detection_cv(rows,observed)}
        if name=="primary":
            rice, rice_audit=unique_hits(data/"rice_map.tsv","_orSa",95,.45,.30)
            item["rice_alignment"]=rice_audit
            item["family_bridge"]=write_family_bridge(a.bridge,rows,rice,observed,fam)
        item["genome_input_controls"]=genome_input_controls(data,identity,qcov,tcov)
        results[name]=item
    a.out.write_text(json.dumps({"pillars_with_spicata_loci":len(rows),"profiles":results},indent=2)+"\n")


if __name__=="__main__":
    main()
