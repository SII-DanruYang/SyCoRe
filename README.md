# BioGPU

BioGPU evaluates candidate whole-genome duplication (WGD) events on a fixed
species tree. A two-pass likelihood calculation reuses subtree and outside
messages across branches. The verification suite compares numerical results,
held-out fits and chromosome-level predictions. CUDA is optional for a first run.

## Reproduce the reference checks

The bundled R13 archive is stored in two parts. The launcher and runner tests
reassemble it automatically using Bash and GNU coreutils. Allow 14 MB of
writable space under `gpu-run/data`. For manual setup run `bash gpu-run/restore.sh`.

Use Linux x86-64, Python 3.12 with venv, and Bash. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r gpu-run/requirements.txt
(cd gpu-run && python -m unittest discover -s tests -v)
export GPU_RUN_PYTHON="$PWD/.venv/bin/python"
bash gpu-run/run.sh --quick --out out/quick
```

On a host with a visible NVIDIA GPU, install the CUDA wheels in the same
environment **before** running the launcher. Use a driver compatible with CUDA 12.8.

```bash
python -m pip install -r gpu-run/requirements-cuda.txt
CUDA_VISIBLE_DEVICES=0 bash gpu-run/run.sh --quick --out out/cuda
```

Without a visible device the launcher uses NumPy. Check **compute_device** and
**status** in `out/quick/compare.json`. An unusable detected GPU causes failure.
See the [CPU receipt](validation/cpu-quick.json) and [execution guide](gpu-run/README.md).
The full protocol runs with `bash gpu-run/run.sh --full --out out/full`.
Use fresh output directories. Failure returns a nonzero exit code.

| Quick check | Expected result |
|---|---|
| Two refits on the root-prior comparison | 3,253 held-out families, ρ minus core ≈ 5.430516 nats |
| FP64 numerical checks | 819 pair scores and 2,106 conditional three-event scores |
| Chromosome holdout | 4,843 anchored pillars, three Brier score checks |

The quick comparison covers one fold and one parameter setting. Its sign does
not establish a preferred event across priors. CPU parity cannot establish GPU speedup.

## Run a standalone example

```bash
mkdir -p out
python benchmarks/wgd_scan/benchmark_wgd_scan.py --taxa 8 --families 64 \
  --states 16 --path --compress --bootstrap-replicates 5 --bootstrap-checks 0 \
  --out out/scan.json
```

For this synthetic example, inspect all 18 candidate gains against full pruning
and all five bootstrap draws against cached-path reruns. For custom inputs see
`--help` and the [branch scan notes](docs/wgd-edge-scan.md).

## Source and data

- [Frozen runner](gpu-run/) contains the exact kernels, reference values and
  [checksummed inputs](gpu-run/data/MANIFEST.tsv) used by the verification protocol.
- [Research scripts](benchmarks/wgd_scan/) include exploratory analyses.
  Some require additional source datasets or plotting packages. The frozen
  runner is the supported entry point for the bundled experiments.
- [Provenance and reuse](docs/provenance.md) identifies versions and restrictions.

For review, record the repository commit, command, Python version, hardware,
driver and output receipt. Report reproducibility issues through this repository
with the failing metric and sanitized logs.
