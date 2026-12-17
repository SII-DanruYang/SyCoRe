# SyCoRe

**Synteny-informed modelling of correlated gene-copy recovery for whole-genome duplication (WGD) inference, with reusable phylogenetic messages and CPU/GPU numerical validation.**

SyCoRe (Synteny-informed Correlated Recovery) is a research software framework for calibrating correlated gene-copy recovery from independent syntenic evidence and evaluating candidate whole-genome duplication events from gene-family copy-number data on a fixed, dated species tree. It brings together a branch-wise likelihood-scanning method, computational benchmarks, FP64 CPU/GPU scoring checks, and a reproducible validation runner.

Its central computational idea is to avoid recomputing the likelihood over the entire species tree for every candidate WGD placement. SyCoRe reuses likelihood information from the subtree below a candidate branch and the remainder of the tree, allowing alternative branch transitions to be evaluated through local likelihood updates.

This repository contains both the research implementation and a packaged validation workflow. It is intended for method development, numerical verification, and comparative-genomics analyses—not as a general-purpose phylogenetic inference package or an automatic genome-annotation pipeline.

## What SyCoRe provides

- **WGD branch scanning** — evaluates a candidate duplication event on eligible internal branches of a supplied species tree, over a user-defined grid of duplicate-retention probabilities.
- **Likelihood-based comparison** — compares each event model with a no-event background model using gene-family copy-number observations.
- **Efficient tree-message reuse** — combines postorder inside messages with preorder outside context to calculate local likelihood ratios without repeating full-tree pruning for every candidate.
- **Ascertainment-aware scoring** — supports likelihood conditioning on observing at least two copies across the sampled taxa, with the corresponding correction applied to candidate models.
- **Family-level uncertainty analysis** — supports family bootstrap resampling and, where appropriate, compression of identical copy-number profiles.
- **Model and data sensitivity analyses** — includes background-rate fitting, copy-detection sensitivity analyses, and evaluations on independent lineage and chromosome-level data.
- **Numerical qualification** — checks selected FP64 scoring workloads against CPU references and compares optimized calculations with independent likelihood implementations.

## Method overview

For a given species tree and gene-family copy-number matrix, the branch-scanning workflow follows four main steps:

1. **Define the background model.** Specify the species tree, finite copy-number state space, root-state prior, and background birth and death rates.
2. **Construct candidate WGD models.** Place one candidate event at the midpoint of each eligible internal branch and evaluate the requested duplicate-retention probabilities.
3. **Evaluate likelihood changes efficiently.** A postorder pass calculates the likelihood contributions from descendant subtrees. A preorder pass propagates the context from the rest of the tree. Replacing the transition on one branch can then be evaluated using a local contraction of these messages.
4. **Compare and assess candidates.** Calculate log-likelihood gains relative to the no-event model, rank candidate branch/retention combinations, and optionally assess uncertainty with family-level bootstrap resampling.

The optimized branch scan is checked against cached-path updates and full-tree pruning on selected workloads. The algorithm and its assumptions are described in [Branch-wise WGD likelihood scanning](docs/wgd-edge-scan.md).

## Computational design

SyCoRe contains CPU and GPU components, but not every stage is GPU-accelerated.

- **CPU research workflow:** the branch-scanning implementation in `benchmarks/wgd_scan/` uses NumPy/SciPy-based likelihood calculations and includes synthetic and empirical benchmarks.
- **GPU-qualified scoring workflow:** selected FP64 pairwise and conditional-three-event scoring workloads in `gpu-run/science/` have CUDA execution paths and are checked against CPU reference scores.
- **Validation and fitting:** the packaged runner also performs model refits, lineage checks, and chromosome-holdout checks. These stages include CPU-executed work; the presence of a CUDA device should not be interpreted as GPU acceleration of the entire analysis.

The packaged runner automatically uses a visible, usable NVIDIA GPU for its supported CUDA workload. When no GPU is visible, it runs the corresponding CPU path. A detected but unusable CUDA installation is reported as a failure rather than silently treated as a successful GPU run.

## Repository structure

| Path | Description |
|---|---|
| `benchmarks/wgd_scan/` | Research implementation of branch-wise WGD likelihood scanning; synthetic benchmarks, empirical-data preparation, profiling, bootstrap, and sensitivity-analysis scripts. |
| `gpu-run/` | Packaged execution and validation workflow, including the launcher, runner, numerical comparisons, and input manifest. |
| `gpu-run/science/` | FP64 scoring implementations, CUDA qualification, and supporting scientific-analysis scripts. |
| `gpu-run/tests/` | Unit and regression tests for the packaged workflow. |
| `gpu-run/data/` | Versioned input data, reference results, checksums, and the split reproducibility archive used by the runner. |
| `docs/` | Method documentation, copy-detection sensitivity analysis, scientific interpretation, and data/software provenance. |
| `validation/` | Recorded validation receipts. |
| `.github/workflows/` | Continuous-integration configuration. |

## Getting started

The packaged validation runner is the simplest way to check the repository's integrated workflow.

From the repository root on Linux x86-64:

```bash
bash gpu-run/run.sh --quick --out out/quick
```

For the extended validation protocol:

```bash
bash gpu-run/run.sh --full --out out/full
```

The runner restores the bundled split archive when needed, verifies packaged inputs against `gpu-run/data/MANIFEST.tsv`, and writes machine-readable receipts to the selected output directory. It supports Python 3.9–3.12 in its native execution path; an available Docker installation may be used instead. The CUDA path requires an NVIDIA driver compatible with the packaged CUDA 12.8 wheels.

For the runner's environment behavior, validation stages, expected outputs, and data details, see the [execution and validation guide](gpu-run/README.md).

## Scientific scope and interpretation

WGD branch rankings are conditional on the model and data supplied to the analysis. The current branch-scanning formulation uses:

- a fixed, dated species tree;
- a homogeneous background birth–death process;
- a finite copy-number state space and a specified root prior;
- one candidate WGD event per alternative, placed at the branch midpoint;
- a tested grid of duplicate-retention probabilities; and
- an ascertainment correction for the specified observed-copy inclusion rule.

Consequently, a high-scoring branch is evidence of relative support **under these assumptions**, not by itself proof that a WGD occurred at that location. Taxon sampling, copy-number detection, background-rate estimation, root-prior choice, and model misspecification can affect the ranking. The repository includes a dedicated analysis of copy-detection sensitivity in [Can missed copies explain the placement of Poaceae rho?](docs/grass-copy-detection.md).

## Documentation

- [Branch-wise WGD likelihood scanning](docs/wgd-edge-scan.md) — model formulation, inside/outside message reuse, benchmarks, and reference comparisons.
- [Copy-detection sensitivity analysis](docs/grass-copy-detection.md) — how imperfect copy recovery can affect candidate-branch rankings.
- [Execution and validation guide](gpu-run/README.md) — runner modes, compute backends, validation checks, and output receipts.
- [Provenance and reuse](docs/provenance.md) — source snapshots, bundled data provenance, and reuse restrictions.
- [Input manifest](gpu-run/data/MANIFEST.tsv) — file sizes and SHA-256 checksums for packaged inputs.

## Data and licensing

The repository includes third-party datasets and a nested reproducibility archive with their own provenance and reuse conditions. These terms are not interchangeable with a software license. **No repository-wide software license is declared in this snapshot.** Before redistributing the repository, its bundled archive, or any individual dataset, review [the provenance notes](docs/provenance.md) and the source-specific terms documented in [the execution guide](gpu-run/README.md).

## Citing SyCoRe

Please cite the software using the metadata in [`CITATION.cff`](CITATION.cff).
GitHub can use this file to display the repository's citation information.
For a manuscript-specific citation, cite the corresponding paper separately.
