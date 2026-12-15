"""Make the paired-recovery validation and matched-runtime figure."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration",type=Path)
    p.add_argument("benchmark",type=Path)
    p.add_argument("profiled",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    c=json.loads(a.calibration.read_text())["profiles"]["primary"]
    b=json.loads(a.benchmark.read_text())["scenarios"]["archive_correlated"]["matched_path_reference"]
    grid=json.loads(a.profiled.read_text())
    teal,orange,gray,ink="#17796E","#BE6845","#657374","#20383D"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                         "svg.fonttype":"none"})
    fig,axes=plt.subplots(1,3,figsize=(8.9,2.95),layout="constrained",
                          gridspec_kw={"width_ratios":[1.08,1.13,.94]})
    ax=axes[0]
    reference=c["strata"]["0"]["2"]
    n=reference["pillars"]
    x=np.arange(3)
    obs=np.asarray(reference["observed_copies_by_pillar"])
    expected=np.asarray(reference["expected_by_independent_thinning"])
    ax.bar(x-.17,obs/n,width=.30,color=teal,label="Archived recovery")
    ax.bar(x+.17,expected/n,width=.30,facecolor="white",edgecolor=orange,lw=1.25,label="Independent model")
    for i,v in enumerate(obs):
        ax.text(i-.17,v/n+.016,str(v),ha="center",weight="bold",fontsize=7)
    ax.set(title="a   Matching retained duplicate pairs",xticks=x,xticklabels=["Neither","One","Both"],
           xlabel="Genome copies recovered from archive",ylabel="Fraction of 1,322 pairs",ylim=(0,.79))
    ax.legend(frameon=False,loc="upper right",fontsize=6.4)
    ax=axes[1]
    chrom=c["correlated_detection"]["leave_one_chromosome_out"]
    keys=sorted(chrom)
    ys=[chrom[k]["heldout_correlated_log_score_gain"] for k in keys]
    xpos=np.arange(1,len(ys)+1)
    ax.vlines(xpos,0,ys,colors=teal,lw=1.2)
    ax.scatter(xpos,ys,c=teal,s=16,zorder=3)
    ax.axhline(0,color=gray,lw=.8)
    ax.grid(axis="y",color="#E5EBE9",lw=.65)
    ax.set_axisbelow(True)
    ax.set(title="b   Predicting unseen chromosomes",xticks=xpos,xticklabels=[k[-2:].lstrip("0") for k in keys],
           xlabel="Held-out S. spicata chromosome",ylabel="Correlated − independent log score",ylim=(0,24))
    ax=axes[2]
    times=[b["block_build_plus_same_resamples_s"],b["total_s"]]
    ax.set_xscale("log")
    ax.hlines(1,*times,color="#C8D7D5",lw=1.7)
    ax.scatter(times,[1,1],color=[teal,orange],s=28,zorder=4)
    for i,(t,color,label) in enumerate(zip(times,(teal,orange),("Block sums","Cached paths"))):
        ax.annotate(f"{t:.2f} s",(t,1),xytext=(0,8),textcoords="offset points",
                    ha="left" if i==0 else "right",color=color,weight="bold")
        ax.annotate(label,(t,1),xytext=(0,-8),textcoords="offset points",
                    ha="left" if i==0 else "right",va="top",fontsize=7,color=color)
    ax.text(.5,.35,f"{grid['candidate_grid_resample_scores']/1e6:.1f} million scores\nwith grid profiling",
            transform=ax.transAxes,ha="center",va="center",color=ink,fontsize=8)
    ax.text(.5,.14,f"{grid['score_factorization_wall_s']+grid['profile_aggregation_wall_s']:.1f} s · {grid['workers']} CPU workers",
            transform=ax.transAxes,ha="center",color=gray,fontsize=7)
    ax.set(title="c   Matched wall-time comparison",xlim=(.45,65),xticks=[.5,1,5,10,50],
           xticklabels=["0.5","1","5","10","50"],ylim=(-.06,1.41),yticks=[],
           xlabel=f"Seconds for {b['replicates']} matched resamples")
    for ax in axes:
        ax.title.set_fontweight("bold")
        ax.title.set_color(ink)
        ax.title.set_fontsize(8.8)
        ax.title.set_position((0,1.03))
        ax.title.set_ha("left")
    for ext in ("svg","pdf","png"):
        fig.savefig(a.out.with_suffix("."+ext),bbox_inches="tight",facecolor="white",dpi=270)


if __name__=="__main__":
    main()
