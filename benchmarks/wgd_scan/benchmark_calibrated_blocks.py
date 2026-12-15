"""Benchmark sparse chromosome-block resampling on calibrated Poaceae data."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from grass_detection_sweep import descendant_tips, mrca
from wgd_edge_scan import path_scan, read_tree, scan, scan_block_scores, transitions, with_tip_detection


def load_panel(count_path, bridge_path, taxa):
    with bridge_path.open(newline="") as handle:
        bridge = {r["family"]: r for r in csv.DictReader(handle, delimiter="\t")}
    counts, blocks, paired_old, paired_new, paired_blocks = [], [], [], [], []
    tip = taxa.index("Stre_spic")
    with count_path.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            item = bridge.get(row["Family ID"])
            if item is None:
                continue
            y = [int(row[t]) for t in taxa]
            block = item["rice_chromosome"]
            counts.append(y)
            blocks.append(block)
            if y[tip] == int(item["pillar_recovered_copies"]):
                replacement = y.copy()
                replacement[tip] = int(item["pillar_genomic_copies"])
                paired_old.append(y)
                paired_new.append(replacement)
                paired_blocks.append(block)
    return tuple(np.asarray(x) for x in (counts, blocks, paired_old, paired_new, paired_blocks))


def summarize(cases, gains, draws, focal, labels):
    edge_order = list(dict.fromkeys(case[0] for case in cases))
    head = [next(i for i, case in enumerate(cases) if case[0] == e) for e in edge_order]
    point = np.maximum.reduceat(gains, head)
    boot = np.maximum.reduceat(draws, head, axis=1)
    ranked = np.argsort(-point, kind="stable")
    ranks = {edge_order[k]: i+1 for i,k in enumerate(ranked)}
    rho, core = [edge_order.index(e) for e in focal]
    differences = boot[:,rho] - boot[:,core]
    winners = np.bincount(boot.argmax(axis=1), minlength=len(edge_order))
    return {
        "rho_rank": ranks[focal[0]], "core_rank": ranks[focal[1]],
        "rho_minus_core": float(point[rho]-point[core]),
        "rho_core_block_interval": list(map(float,np.quantile(differences,[.025,.975]))),
        "resampled_share_rho_over_core": float(np.mean(differences>0)),
        "rho_wins_all_branches": int(winners[rho]),
        "core_wins_all_branches": int(winners[core]),
        "top_edges": [{"edge": edge_order[k], "branch": labels[edge_order[k]], "gain": float(point[k]),
                       "resampled_wins": int(winners[k])} for k in ranked[:5]],
    }


def timed_reference(tree, counts, groups, prior, base, alternatives, cases, weights, expected):
    started = perf_counter()
    errors = []
    for multiplicity, scores in zip(weights, expected):
        freq = multiplicity[groups]
        present = freq > 0
        _, ref = path_scan(tree,counts[present],prior,base,alternatives,cases,mode="two_or_more",weights=freq[present])
        exact = np.asarray([ref[c] for c in cases])
        np.testing.assert_allclose(exact,scores,rtol=5e-10,atol=1e-8)
        errors.append(float(np.max(np.abs(exact-scores))))
    return {"replicates":len(weights), "total_s":perf_counter()-started, "max_score_error":max(errors)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree",type=Path,required=True)
    p.add_argument("--counts",type=Path,required=True)
    p.add_argument("--bridge",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resamples",type=int,default=2048)
    p.add_argument("--check",type=int,default=8)
    p.add_argument("--full-panel",action="store_true",help="Also scan the complete archive under three detection profiles")
    a=p.parse_args()
    if a.resamples<=0 or not 0<a.check<=a.resamples:
        p.error("Require resamples >= check > 0")
    tree=read_tree(a.tree)
    tips=descendant_tips(tree)
    focal=(mrca(tips,"Stre_angu","Oryz_sati"),mrca(tips,"Erag_tef","Oryz_sati"))
    counts,blocks,older,genome,paired_blocks=load_panel(a.counts,a.bridge,tree.tip_names)
    if not len(counts) or not len(older):
        p.error("The bridge must yield both matched families and a copy-substitution panel")
    tip=tree.tip_names.index("Stre_spic")
    profile=json.loads(a.calibration.read_text())["profiles"]["primary"]["correlated_detection"]
    grid=(.005,.01,.02,.035,.05,.075,.10,.15,.20,.30,.40,.50,.65,.80)
    states=64
    prior=np.r_[0.,np.exp(-np.arange(states-1)/2)]
    prior/=prior.sum()
    base, alternatives=transitions(tree,states,0.0033335100774469903,0.009435645663908337,grid)
    scenarios=[
        ("archive_complete",counts,blocks,1.,0.),
        ("archive_independent",counts,blocks,profile["p"],0.),
        ("archive_correlated",counts,blocks,profile["p"],profile["correlation"]),
        ("paired_ledger_archive",older,paired_blocks,1.,0.),
        ("paired_ledger_genome",genome,paired_blocks,1.,0.),
    ]
    scenarios += [(f"leaveout_calibration_{k}",counts,blocks,v["p"],v["correlation"])
                  for k,v in profile["leave_one_chromosome_out"].items()]
    records={}
    for name,y,group,prob,corr in scenarios:
        d=np.ones(len(tree.tip_names))
        r=np.zeros(len(tree.tip_names))
        d[tip]=prob
        r[tip]=corr
        b,alt=with_tip_detection(tree,base,alternatives,d,r)
        all_groups, inverse=np.unique(group,return_inverse=True)
        weights=np.random.default_rng(1679).multinomial(
            len(all_groups),np.full(len(all_groups),1/len(all_groups)),size=a.resamples
        ).astype(float)
        started=perf_counter()
        labels,cases,by_block=scan_block_scores(tree,y,prior,b,alt,group,mode="two_or_more")
        buildup=perf_counter()-started
        np.testing.assert_array_equal(labels,all_groups)
        started=perf_counter()
        draws=weights @ by_block
        apply=perf_counter()-started
        item={"families":len(y),"blocks":len(labels),"block_counts":dict(zip(labels,map(int,np.bincount(inverse)))),
              "candidates":len(cases),"p":prob,"within_family_correlation":corr,
              "block_score_build_s":buildup,"resample_aggregate_s":apply,
              "bytes_block_score_cache":by_block.nbytes,
              "bytes_same_float_family_score_matrix":len(y)*len(cases)*8,
              "bytes_block_weight_matrix":weights.nbytes,
              "bytes_same_float_expanded_weight_matrix":a.resamples*len(y)*8}
        item.update(summarize(cases,by_block.sum(axis=0),draws,focal,tree.label))
        if name=="archive_correlated":
            started=perf_counter()
            prediction=weights[:a.check] @ by_block
            same_subset=buildup+perf_counter()-started
            item["matched_path_reference"]=timed_reference(
                tree,y,inverse,prior,b,alt,cases,weights[:a.check],prediction)
            item["matched_path_reference"]["block_build_plus_same_resamples_s"]=same_subset
            item["matched_path_reference"]["matched_speedup"]=item["matched_path_reference"]["total_s"]/same_subset
        records[name]=item
        print(name,item["families"],item["candidates"],item["rho_rank"],item["core_rank"],
              round(item["rho_minus_core"],3),round(buildup,3),round(apply,3),flush=True)
    full_panel={}
    if a.full_panel:
        with a.counts.open(newline="") as handle:
            big=np.asarray([[int(row[t]) for t in tree.tip_names]
                            for row in csv.DictReader(handle,delimiter="\t")])
        mask=np.asarray([bool(children) for children in tree.children[:-1]])
        edges=np.flatnonzero(mask)
        for name,prob,corr in [("complete",1.,0.),("independent",profile["p"],0.),
                               ("correlated",profile["p"],profile["correlation"])]:
            d=np.ones(len(tree.tip_names));d[tip]=prob
            r=np.zeros(len(tree.tip_names));r[tip]=corr
            b,alt=with_tip_detection(tree,base,alternatives,d,r)
            started=perf_counter()
            _,gains,_=scan(tree,big,prior,b,alt,mode="two_or_more",internal_only=True)
            rank=edges[np.argsort(-gains[edges].max(axis=1),kind="stable")].tolist()
            full_panel[name]={"families":len(big),"rho_rank":rank.index(focal[0])+1,
                              "core_rank":rank.index(focal[1])+1,"top_branch":tree.label[rank[0]],
                              "rho_minus_core":float(gains[focal[0]].max()-gains[focal[1]].max()),
                              "wall_s":perf_counter()-started}
            print("full",name,full_panel[name],flush=True)
    a.out.write_text(json.dumps({"resamples_per_scenario":a.resamples,"retention_grid":grid,
                                 "taxa":len(tree.tip_names),"states":states,
                                 "scenarios":records,"full_panel":full_panel},indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
