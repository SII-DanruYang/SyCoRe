# Scanning tree branches for whole-genome duplication

The [Poaceae copy-detection follow-up](grass-copy-detection.md) tests whether imperfect recovery accounts for the observed branch disagreement.

The likelihood calculation evaluates one WGD at a time on every non-root internal branch. It uses a fixed species tree, homogeneous birth and death rates, a fixed root prior, and a grid of duplicate-retention probabilities. An event occurs at the branch midpoint. A birth or duplication beyond the upper copy-count boundary exits the finite state space. The method conditions each model on observing at least two total copies across the sampled taxa.

A postorder pass computes the likelihood of the observations below each edge given the child state. A preorder pass computes the likelihood of observations outside that subtree, weighted by the parent-state probabilities. With outside message $u_e$ and inside message $v_e$, replacing transition $P_e$ by $P'_e$ changes likelihood by the ratio $(u_e^T P'_e v_e)/(u_e^T P_e v_e)$. The messages' normalization factors cancel. The same passes compute the ascertainment correction using the all-zero pattern and the patterns with one copy at a single tip. This evaluates each candidate using a local contraction and reuses the rest of the tree. The cached-path comparator recomputes only the ancestors of the changed edge. The full-pruning comparator propagates likelihoods through the whole tree for each candidate.

The family bootstrap reuses per-family log-likelihood gains. For each block of families, it multiplies the candidate gains by the matrix of resample multiplicities, then adds the shared ascertainment correction with the total multiplicity of each replicate. This is equivalent to pruning each bootstrap table with the same model parameters, tree and grid. The bootstrap varies the sampled families under those fixed assumptions.

## Single-thread timings

| Input | Taxa | Families | Candidates | Two passes | Cached path | Full pruning |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic | 128 | 1,024 | 378 | 0.57 s | 0.72 s | 46.13 s for all 378 |
| Synthetic | 512 | 4,096 | 1,530 | 7.38 s | 18.17 s | 51.13 s for 24 checked |
| Synthetic | 1,024 | 16,384 | 3,066 | 35.16 s | 118.42 s | 94.90 s for six checked |
| Poaceae and outgroups | 50 | 16,265 | 144 | 2.68 s | 11.75 s | 5.90 s for six checked |

All cached-path candidates agreed with two passes to absolute error below $1.5\times10^{-11}$ in these four scans. The sampled full-pruning checks on the 1,024-taxon tree had maximum absolute discrepancy of $1.50\times10^{-8}$ in log-likelihood gain. The subtotals for full pruning include a baseline traversal. Timings record individual runs and can vary with shared host load.

| Family bootstrap, 1,000 replicates | Draws | Two-pass scoring of all replicates | Cached-path reruns | Max absolute gain difference |
|---|---:|---:|---:|---:|
| WGDgc published simulation | 0.41 s | 0.12 s | 30.20 s for all 1,000 | $2.27\times10^{-12}$ |
| Poaceae and outgroups, initial rates | 1.32 s | 3.33 s | 31.22 s for three checked | $9.09\times10^{-12}$ |
| Poaceae and outgroups, fitted rates | 0.91 s | 4.14 s | 22.76 s for one checked | $5.46\times10^{-12}$ |
| Synthetic, 1,024 taxa and 16,384 families | 1.16 s | 49.40 s | 108.00 s for one checked | $3.64\times10^{-11}$ |

The simulation recovers the reference branch in every resample. Scoring is 251 times faster than the matched cached-path run. With the same bootstrap draws included in both times, the matched speedup is 58 times. The Poaceae analysis at the initial rates favors the null in every resample. At the fitted rates the younger core Poaceae branch wins in all 1,000 resamples. This bootstrap holds rates and tree fixed and resamples families independently. Timings in the bootstrap table exclude input parsing, transition setup and reference checks from the two-pass column.

The largest bootstrap scored 3,066,000 candidate–replicate combinations in 50.56 seconds including resample draws. Its checked cached-path replicate took 108 seconds, which extrapolates to about 30 hours for 1,000 independent reruns at the same cost per replicate. The 30 hours are an extrapolation from one observed replicate. The companion scan without family resampling independently compares all 3,066 candidates against cached-path scores. The GPU timings reported in earlier work cover a different pruning workload.

## Verification and data

- WGDgc 1.3 `sampleData1` is a published simulation with 6,000 gene families and a WGD on the branch leading to the ancestor of A and B. The highest-scoring model recovered that branch at the correct retention probability of 0.6. The test uses the published simulation parameters and a separate FP64 full-pruning implementation as reference. [WGDgc](https://pages.stat.wisc.edu/~ane/wgd/)
- The Karum et al. Arabidopsis dataset has 22,083 gene families on a dated five-species tree. Grouping identical copy-count vectors leaves 1,713 distinct vectors with integer weights and preserves the likelihood. With 400 states the scan took 17.06 s uncompressed and 1.35 s compressed, with the same candidate rankings and less than $4\times10^{-12}$ maximum difference. At the CAFE5 study's reported turnover rate of 0.0118, a positive-support truncated geometric root prior, and the tested retention grid of 0.2, 0.5 and 0.8, every candidate scored below the null model. The best candidate had a log-likelihood gain of −2,342.79. The scores and rankings were identical with 400 and 448 states. WGD inference calls for fitting the background rates, checking root-prior sensitivity and comparing trees that cover the proposed event. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13732473/) · [Pinned source files](https://github.com/piyalkarum/GeneFamilyEvolution/tree/78db7a1e9528cb23bda8a0678ab20e8d8bff5415/data)
- Zhang et al. released a dated tree and 16,433 gene-family trees for a Poaceae analysis. The source tip labels give 50 matching Poaceae and outgroup samples and two samples outside the dated tree. The benchmark counts gene-tree tips by taxon, discards rows with fewer than two copies or more than 40 in any taxon, and retains 16,265 families. These are observed tips after the source study's filtering. An independent Newick parser reproduced the counts in all 100 audited source files. With the initial rates, all 144 candidates scored below the null. After fitting the rates under the null and expanding the retention grid, the rho branch had a gain of +295.92 and ranked 13th of 48 branches by its best tested retention. The core Poaceae branch ranked first with +5,266.67. Zhang et al. use synteny to link duplication signals on the core Poaceae branch to the earlier rho event. Our fit uses a homogeneous background shared across candidates and a single event. It tests whether the count-only model can recover that reference location under those assumptions. [Paper and Fig. 2](https://doi.org/10.1038/s41467-024-47428-9) · [Pinned dataset](https://doi.org/10.6084/m9.figshare.25377439.v1)
- Shi and Van de Peer's seven-species analysis provides a published comparison of an ancestral seed-plant event and an ancestral angiosperm event, with WGDgc likelihoods reported for four models and gene families grouped by dosage sensitivity. Its published event and no-event alternatives give a more suitable scientific validation target than the five-species Arabidopsis input. The Dryad archive link rejected the download from this environment. [Paper](https://doi.org/10.1126/sciadv.aea9797) · [Dataset](https://doi.org/10.5061/dryad.gb5mkkx3z)

## Reproduce

Run from the root of the repository with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Biopython 1.88. The synthetic counts and branch lengths are generated from fixed seeds. Each benchmark uses one OpenBLAS thread on an Intel Xeon Platinum 8573C. Scan timings exclude transition construction and data input. The output lists the subset of candidates checked by full pruning through its count. The comparator selects evenly spaced positions in a deterministic ordering including both endpoints.

```bash
export OPENBLAS_NUM_THREADS=1
script=benchmarks/wgd_scan/benchmark_wgd_scan.py
python "$script" --path --out /tmp/wgd_scan_128_cpu.json
python "$script" --taxa 512 --families 4096 --states 48 --reference-cases 24 \
  --path --out /tmp/wgd_scan_512_cpu.json
python "$script" --taxa 1024 --families 16384 --states 40 --reference-cases 6 \
  --path --out /tmp/wgd_scan_1024_cpu.json
python "$script" --taxa 1024 --families 16384 --states 40 --reference-cases 1 \
  --batch 128 --reference-batch 128 --bootstrap-replicates 1000 \
  --out /tmp/wgd_scan_1024_bootstrap_cpu.json

source=https://raw.githubusercontent.com/piyalkarum/GeneFamilyEvolution/78db7a1e9528cb23bda8a0678ab20e8d8bff5415/data
curl -fLsS "$source/datedSpeciesTree.txt" -o /tmp/datedSpeciesTree.txt
curl -fLsS "$source/orthoGroups.tab" -o /tmp/orthoGroups.tab
for states in 400 448; do
  python "$script" --tree /tmp/datedSpeciesTree.txt --counts /tmp/orthoGroups.tab \
    --birth .0118 --death .0118 --states "$states" --compress --path \
    --out "/tmp/wgd_arabidopsis_${states}_cpu.json"
done
python "$script" --tree /tmp/datedSpeciesTree.txt --counts /tmp/orthoGroups.tab \
  --birth .0118 --death .0118 --states 400 --reference-cases 1 \
  --out /tmp/wgd_arabidopsis_400_uncompressed_cpu.json

curl -fLsS https://ndownloader.figshare.com/files/44964391 -o /tmp/grass-time.nex
curl -fLsS https://ndownloader.figshare.com/files/44964394 -o /tmp/grass-genes.tgz
python benchmarks/wgd_scan/prepare_grass_counts.py /tmp/grass-time.nex /tmp/grass-genes.tgz /tmp/grass
python "$script" --tree /tmp/grass/grass_dated_overlap.nwk --counts /tmp/grass/grass_gene_tree_counts.tsv \
  --states 64 --birth .015 --death .012 --compress --path --reference-cases 6 \
  --top 144 --out /tmp/wgd_grass_64_cpu.json
python "$script" --tree /tmp/grass/grass_dated_overlap.nwk --counts /tmp/grass/grass_gene_tree_counts.tsv \
  --states 64 --birth .015 --death .012 --compress --path --reference-cases 6 \
  --bootstrap-replicates 1000 --bootstrap-checks 3 --out /tmp/wgd_grass_bootstrap_cpu.json
python "$script" --tree /tmp/grass/grass_dated_overlap.nwk --counts /tmp/grass/grass_gene_tree_counts.tsv \
  --states 64 --birth .015 --death .012 --fit-null-rates --retention .01 .03 .05 .1 .2 .5 .8 \
  --compress --reference-cases 6 --top 336 --out /tmp/wgd_grass_fitted_cpu.json
python "$script" --tree /tmp/grass/grass_dated_overlap.nwk --counts /tmp/grass/grass_gene_tree_counts.tsv \
  --states 64 --birth .0033335100774469903 --death .009435645663908337 \
  --retention .01 .03 .05 .1 .2 .5 .8 --compress --reference-cases 3 \
  --bootstrap-replicates 1000 --out /tmp/wgd_grass_fitted_bootstrap_cpu.json
```

For the WGDgc benchmark, extract `data/sampleData1.rda` from the [pinned source package](https://cran.r-project.org/src/contrib/Archive/WGDgc/WGDgc_1.3.tar.gz). Export the `sampleData1` data frame as a tab-separated table and save the unmarked species tree below.

```bash
Rscript -e 'load("WGDgc/data/sampleData1.rda"); write.table(sampleData1, "/tmp/sampleData1.tsv", sep="\t", row.names=FALSE, quote=FALSE)'
cat > /tmp/sampleData1.nwk <<'TREE'
(D:18.03,(C:12.06,(B:7.06,A:7.06):5.00):5.97);
TREE
python "$script" --tree /tmp/sampleData1.nwk --counts /tmp/sampleData1.tsv \
  --birth .02 --death .03 --root-count 1 --states 48 --retention .2 .6 .8 \
  --path --out /tmp/wgd_package_sample_cpu.json
python "$script" --tree /tmp/sampleData1.nwk --counts /tmp/sampleData1.tsv \
  --birth .02 --death .03 --root-count 1 --states 48 --retention .2 .6 .8 --path \
  --bootstrap-replicates 1000 --bootstrap-checks 0 --out /tmp/wgd_package_sample_bootstrap_cpu.json
```
