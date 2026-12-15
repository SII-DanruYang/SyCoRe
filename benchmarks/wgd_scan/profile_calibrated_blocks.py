"""Profile finite turnover and root-prior grids on every resampled chromosome set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_calibrated_blocks import load_panel, summarize
from grass_detection_sweep import descendant_tips, mrca
from wgd_edge_scan import read_tree, scan_block_scores, transitions, with_tip_detection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree",type=Path,required=True)
    p.add_argument("--counts",type=Path,required=True)
    p.add_argument("--bridge",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resamples",type=int,default=8192)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    tree=read_tree(a.tree)
    y,blocks,*_=load_panel(a.counts,a.bridge,tree.tip_names)
    labels=np.unique(blocks)
    tips=descendant_tips(tree)
    focal=(mrca(tips,"Stre_angu","Oryz_sati"),mrca(tips,"Erag_tef","Oryz_sati"))
    profiles=json.loads(a.calibration.read_text())["profiles"]
    tip=tree.tip_names.index("Stre_spic")
    retention=(.005,.01,.02,.035,.05,.075,.10,.15,.20,.30,.40,.50,.65,.80)
    rates=list(product((.0025,.0033335100774469903,.0044),(.0075,.009435645663908337,.012)))
    roots=(.20,1-np.exp(-.5),.60)
    empirical=("permissive","primary","strict")
    states=64
    weights=np.random.default_rng(1679).multinomial(
        len(labels),np.full(len(labels),1/len(labels)),size=a.resamples
    ).astype(float)
    specs=list(product(range(len(rates)),roots,empirical))

    def task(spec):
        rate_index,root,regime=spec
        d=np.ones(len(tree.tip_names)); c=np.zeros(len(tree.tip_names))
        assay=profiles[regime]["correlated_detection"]
        d[tip]=assay["p"];c[tip]=assay["correlation"]
        b,alt=with_tip_detection(tree,*base[rate_index],d,c)
        prior=np.r_[0.,(1-root)**np.arange(states-1)]
        prior/=prior.sum()
        names,cases,score,null=scan_block_scores(
            tree,y,prior,b,alt,blocks,mode="two_or_more",return_null=True
        )
        np.testing.assert_array_equal(names,labels)
        return regime,cases,score+null[:,None],null

    began=perf_counter()
    base=[transitions(tree,states,birth,death,retention) for birth,death in rates]
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        tables=list(executor.map(task,specs))
    factoring=perf_counter()-began
    started=perf_counter()
    group_results={}
    for assay in empirical:
        point=null0=scores=null=None
        for regime,cases,absolute,background in tables:
            if regime!=assay:
                continue
            current=weights @ absolute
            current_null=weights @ background
            now=absolute.sum(axis=0)
            now0=background.sum()
            if scores is None:
                point, null0, scores, null = now, now0, current, current_null
            else:
                np.maximum(scores,current,out=scores)
                np.maximum(null,current_null,out=null)
                np.maximum(point,now,out=point)
                null0=max(null0,now0)
        group_results[assay]=summarize(cases,point-null0,scores-null[:,None],focal,tree.label)
    multiplication=perf_counter()-started
    result={"families":len(y),"blocks":len(labels),"model_grid_points":len(tables),"candidates":len(cases),
            "resamples":a.resamples,"candidate_grid_resample_scores":a.resamples*len(cases)*len(tables),
            "tracked_nuisance_parameters":["duplication rate","loss rate","positive geometric root parameter"],
            "rates":rates,"root_grid":roots,"retentions":retention,"workers":a.workers,
            "score_factorization_wall_s":factoring,"archive_matching_profiles":list(empirical),
            "profile_aggregation_wall_s":multiplication,"block_score_cache_bytes":sum(x[2].nbytes+x[3].nbytes for x in tables),
            "dense_family_score_cache_bytes":len(y)*(len(cases)+1)*len(tables)*8,"profiles":group_results}
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
