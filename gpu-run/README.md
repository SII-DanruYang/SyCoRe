# SyCoRe R13 runnable package

Run from the repository's `gpu-run` directory. The frozen R13 replay archive is restored and checksum-verified automatically before execution.

    bash run.sh --quick --out out
    bash run.sh --full --out out-full

Both modes verify each input against the fixed package manifest `data/MANIFEST.tsv` before scientific code runs, including when an alternate data directory is supplied. The first run requires `gdown` (`python3 -m pip install gdown`) or a local copy of the original R31 source ZIP supplied as `SYCORE_SOURCE_ARCHIVE=/path/to/R31_09-BioGPU_v2_20261210.zip`; the restore script extracts the exact nested replay archive and verifies both the source ZIP and nested archive SHA-256. The original source distribution is [available here](https://drive.google.com/file/d/1xDxTXv8FDv-bT0nx2KvS7Yta2c8zWBKH/view). Use --data-dir DIR to supply the same manifest inputs at a different location. Linux x86-64 is the release target. Docker with NVIDIA Container Toolkit uses the pinned Python image and locked CUDA 12.8 wheels. Without nested Docker, the entrypoint creates a Python 3.9–3.12 venv with the same dependency pins. For offline nodes, set PIP_NO_INDEX=1 and PIP_FIND_LINKS to a wheel cache to use the native installer. GPU_RUN_PYTHON selects an already locked interpreter. A visible GPU uses the CuPy FP64 path. When no NVIDIA device is visible, the entrypoint reports CPU fallback and rechecks the same kernels in NumPy. A detected but unusable CUDA installation causes a failure. A single device is used, respecting the first device listed in CUDA_VISIBLE_DEVICES.

The manuscript source is 3a272de6b6fc23383d9826aeba308d98a44d88b9. The independent FP64 CUDA diagnostics use the kernels and input protocol frozen at 33ceaa1947a74c321c81678595a1e616075760ec. They're supplementary implementation checks. They use the stated 40,608 / 233,496 grids, distinct from the older 39,199 grid. The release ZIP embeds the previously published user-private R13 reproducibility archive and openly licensed Brassicaceae inputs.

| Result | Command | Expected | Runtime / GPU memory |
| --- | --- | --- | --- |
| R13 root/copy-state design, one fresh within-design comparison | --quick | Fold 0 / 64 states / minimum root p 0.03. Two new Powell fits score 3,253 held-out families each. ρ−core = +5.430516 nats ±0.05. | Target whole cold run ≤15 min on one GPU host. Fit uses CPU, previous comparable fit times were tens of seconds. |
| CUDA FP64 qualification | --quick | 16-tip synthetic fixture. 819 paired and 2,106 conditional-three-event scores match a new CPU evaluation, atol 1e-8 / rtol 1e-12, identical maximizing tie set. | One NVIDIA GPU, estimate below 2 GiB. |
| R13 four state × bound cells | --full | 80 fresh Powell fits, 260,240 held-out scores. Pooled ρ−core +28.138/+16.873/−5.111/−7.442 nats ±0.05, all ten state-expansion contrasts lower. | CPU fits, estimated 1–3 h at 8 workers and 8 GiB available RAM. SYCORE_FIT_WORKERS defaults to 8. |
| R13 independent lineages | --full | Papilionoideae 35 tips / 8,324 families / ranks 3,2,2,2,2 / positive gain on 5/5 folds. Brassicaceae 22,045 families / third rank on all 20 fold × setting cases. | CPU, budget several minutes. |
| Supplementary one-card real-grass FP64 implementation | --full | 40,608 pair and 233,496 conditional-three-event scores against frozen CPU references. Per-score tolerance above and the same maximizing tie set. | Estimated several hours depending on the GPU. Use a NVIDIA data-center GPU with at least 16 GiB; single-device peak measurement pending. |
| Carried baseline tables | --full | Prior R5 panel and supplement checks rebuilt using frozen numerical records. | CPU, several seconds. |

Read out/compare.json for the PASS/FAIL checks and elapsed verification seconds. out/results.json points to both FP64 stage receipts, the fresh fit JSON/arrays and lineage files. The FP64 receipts keep the synchronized compute window, first use, warm-up and checkpoint writing separate. Timing is diagnostic for the detected hardware. The original 1/8/16-GPU speedup campaign has an independent scheduling and comparison protocol.

Brassicaceae counts and dated Newick come from Karunarathne et al. at 78db7a1e9528cb23bda8a0678ab20e8d8bff5415; their GPL-2.0 license accompanies both inputs. Legume and Poaceae provenance is in the embedded R13 archive. The bundle contains plant count-model and synthetic benchmark inputs.

## R22 grass chromosome holdout

Both modes also recompute the three physical-chromosome blocked fits from the original 4,843-pillar public workbook. CPU executes these small fits; the existing FP64 scan continues to use the detected GPU. All fold identifiers and counts are exact, and floating-point summaries match within 1e-14. The full holdout output is written to `chromosome-holdout.json`. The source comparison is the approved paper tree from PR #20.

Bundled workbook source: Liu et al., *Chromosome-level Streptochaeta genome elucidates the ancestral karyotype and allopolyploid origin of grasses*, Nature Communications (2026), [Supplementary Data 1](https://www.nature.com/articles/s41467-026-76979-2#Sec25), DOI 10.1038/s41467-026-76979-2. The original workbook is included unmodified for non-commercial research under the publisher's [CC BY-NC-ND 4.0 notice](https://creativecommons.org/licenses/by-nc-nd/4.0/).
