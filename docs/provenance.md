# Provenance and interpretation

This SyCoRe review build selects the whole-genome duplication analysis from
the clean source snapshot identified upstream as `90f121d`. Source snapshot
SHA-256:

```
73e73b85460c89d3ed56f7ba3fbd6518b8d9f5ed8f9754432d87db9b3d5831d8
```

Unrelated spatial-expression pilots, editorial drafts and redundant outputs
are omitted. The R13 replay archive is distributed under the neutral filename
`SyCoRe.zip`; its byte size and SHA-256 are recorded in
[`gpu-run/data/MANIFEST.tsv`](../gpu-run/data/MANIFEST.tsv). The archive
contents are an upstream reproducibility input and are not a separate
project identity. The restore script checks both the exact byte count and
SHA-256 before making the archive available. The currently checked-in split
fragments must pass those checks before either run mode can be considered
reproducible; a failed check means the archive payload must be restored from
the original source, not regenerated or silently accepted.

The input manifest retains byte sizes, hashes and modes. Internal storage
paths and Drive identifiers are excluded. No numerical tolerances or
scientific kernels are changed by this packaging cleanup. Source identifiers
inside receipts refer to upstream snapshots. Record the current Git revision
separately.

The CPU receipt was obtained on Linux, Python 3.12, NumPy 2.0.2, SciPy 1.13.1
and Biopython 1.85. The full protocol includes both fresh fits and replay of
archived results. Historical timings in the research notes are contextual.
This snapshot alone does not certify all figures in subsequent manuscripts.

## Rights and attribution

Retain the [Brassicaceae license](../gpu-run/data/brassicaceae/LICENSE) and
the original [data citations and workbook terms](../gpu-run/README.md).
The Liu et al. workbook is supplied unchanged under the source package's
CC BY-NC-ND 4.0 notice. Check rights to the nested archive and all third-party
inputs before public distribution. No new software license is granted here.
Confirm the authors' license choice and permanent release identifier before
public release. For an audit, preserve the exact commit and input manifest.
