# Can missed copies explain the placement of Poaceae rho?

The original manuscript adds planted-event recovery, predictive model comparisons, and an identifiability result.

The 50-taxon count matrix has 16,265 families from the gene trees published by Zhang et al. The two focal branches lead to crown Poaceae (rho, identified by the common ancestor of *Streptochaeta angustifolia* and rice) and core Poaceae (identified by the common ancestor of rice and teff). The published placement of rho uses gene-tree and chromosomal-collinearity evidence. The model here starts from the observed tip counts. [Prior benchmark](wgd-edge-scan.md) · [Zhang et al. (2024)](https://doi.org/10.1038/s41467-024-47428-9)

## Copy detection and observed marker coverage

For an extant latent count $n$, the observation is binomial with $n$ trials and tip-specific detection probability $p$. Composing the terminal transition with this emission kernel leaves the two-pass branch scan exact for the specified finite model. Each alternative is conditioned on at least two **observed** copies, with the ascertainment correction recomputed for each detection profile. The upper observed copy-count filter is an input selection and is outside that likelihood correction.

The 166 published dating alignments supply a separate low-copy marker diagnostic. These were selected for molecular dating, including an explicit requirement to retain *Streptochaeta*. Their occupancy gives a heuristic input for the sensitivity analysis. Zhang et al. separately reported that 19–36 inferred rho-related duplication nodes were supported by the two genome-skimming datasets, compared with 1,010 for the *S. angustifolia* genome and 728 for the *S. spicata* transcriptome. [Paper](https://doi.org/10.1038/s41467-024-47428-9) · [Source archive](https://doi.org/10.6084/m9.figshare.25377439.v1) · [Marker alignments](https://ndownloader.figshare.com/files/44964388)

| Early lineage | Sample type | Occupied markers out of 166 |
|---|---|---:|
| *Guaduella oblongifolia* | Genome skimming | 86 |
| *Puelia ciliata* | Genome skimming | 97 |
| *Pharus latifolius* | Genome | 163 |
| *Streptochaeta angustifolia* | Genome | 165 |
| *Streptochaeta spicata* | Transcriptome | 166 |

## Ranking sensitivity on the 50-taxon panel

| Detection profile | First tested condition where rho beats core Poaceae | Highest overall rank of rho on the tested grid |
|---|---|---:|
| Same probability for all five early taxa | 60%, with core still ahead at 62.5% | 2 |
| Lower probability for the two genome-skimming samples only | 26%, with core still ahead at 27.5% | 3 |
| Lower probability for the two genome-skimming samples and 75% for *S. spicata* | 25%, with core still ahead at 35% | 3 |
| Individual early-tip probabilities set to their marker occupancy | Core leads by 1,742.2 log-likelihood units | 11 for this profile |

The pairwise rank can reverse while rho loses the all-branch search. The top branch changes across profiles, including to the edge leading to *Streptochaeta* under very low detection on all five early tips. With marker occupancy as a heuristic profile, refitting homogeneous null birth and death rates leaves core Poaceae first and rho twelfth, with a gap of 1,769.6 log-likelihood units. Refitting four stronger-thinning scenarios preserves their pairwise reversals and puts rho between second and sixth. A 64-to-96-state check at 25% and 10% skimming detection under the sequencing-type profile preserves the ordering and the reported gaps to one decimal.

These calculations probe the sufficiency of independent per-copy detection under fixed tree and homogeneous turnover. Causal attribution requires calibration of duplicate-copy recovery and a model that accounts for sequence filters and lineage-specific losses.

## Additional checks

- Profiling a background sigma triplication on the Poales stem over nine retention values gave optimum retention zero in the background-only, rho and core models at the fixed homogeneous rates. This held for marker occupancy, 60% detection on all five early tips, and 25% detection on the two skimming tips with 75% on *S. spicata*. The focal rankings were unchanged. The triplication kernel allows two additional copies per ancestral copy, each with the profiled retention probability. The test covers this placement and grid at the stated shared turnover rates. The published study treats sigma and rho as separate ancient events. [Article](https://doi.org/10.1038/s41467-024-47428-9)
- A complementary published HOG tree archive yielded 21 matching species and 9,185 families under the same count-extraction rules. Re-estimating homogeneous null rates at complete detection puts rho eighth and core Poaceae fourth. The branch shared by *Thinopyrum elongatum* and *Triticum aestivum* leads the genome-rich panel. The datasets use different family sets, taxon sets, and gene-tree processing. [HOG archive](https://ndownloader.figshare.com/files/44964379)

## Reproduce

The inputs and dependencies are the same as in the [branch scan](wgd-edge-scan.md). Download the archived dating alignments to compute marker occupancy. Each run writes the inputs and per-scenario scores to JSON.

```bash
export OPENBLAS_NUM_THREADS=1
tree=/tmp/grass/grass_dated_overlap.nwk
counts=/tmp/grass/grass_gene_tree_counts.tsv
audit=benchmarks/wgd_scan/audit_grass_markers.py
sweep=benchmarks/wgd_scan/grass_detection_sweep.py
curl -fLsS https://ndownloader.figshare.com/files/44964388 -o /tmp/grass-dating-alignments.tgz
python "$audit" /tmp/grass-dating-alignments.tgz "$counts" /tmp/grass-markers.json
python "$sweep" --tree "$tree" --counts "$counts" --group all-early \
  --detection 1 .95 .9 .8 .7 .6 .5 .4 .3 .2 .1 .05 --out /tmp/grass-all-early.json
python "$sweep" --tree "$tree" --counts "$counts" --group skimming \
  --detection 1 .75 .5 .35 .3 .275 .26 .25 .15 .1 .05 .02 --out /tmp/grass-skimming.json
python "$sweep" --tree "$tree" --counts "$counts" --group sequencing-type \
  --detection 1 .75 .5 .35 .25 .15 .1 .05 .02 --out /tmp/grass-sequencing-type.json
python "$sweep" --tree "$tree" --counts "$counts" --group marker-occupancy \
  --markers /tmp/grass-markers.json --refit-null --check --out /tmp/grass-markers-refit.json
python "$sweep" --tree "$tree" --counts "$counts" --group marker-occupancy \
  --markers /tmp/grass-markers.json --sigma-retention 0 .025 .05 .1 .2 .35 .5 .65 .8 \
  --check --out /tmp/grass-markers-sigma.json

curl -fLsS https://ndownloader.figshare.com/files/44964379 -o /tmp/grass-hog.tgz
python benchmarks/wgd_scan/prepare_grass_counts.py /tmp/grass-time.nex /tmp/grass-hog.tgz /tmp/grass-hog
python "$sweep" --tree /tmp/grass-hog/grass_dated_overlap.nwk \
  --counts /tmp/grass-hog/grass_gene_tree_counts.tsv --group all-early --detection 1 \
  --refit-null --check --out /tmp/grass-hog-refit.json
```

Independent leaf-state enumeration on a four-tip fixture agreed with terminal composition to a maximum absolute probability difference of $2.78\times10^{-17}$. The `--check` option independently prunes the focal branch models and verifies their ascertainment-corrected log-likelihoods.
