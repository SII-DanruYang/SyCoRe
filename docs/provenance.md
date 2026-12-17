# Provenance and interpretation

This SyCoRe review build selects the whole-genome duplication analysis from
the clean source snapshot identified upstream as `90f121d`. Source snapshot
SHA-256:

```
73e73b85460c89d3ed56f7ba3fbd6518b8d9f5ed8f9754432d87db9b3d5831d8
```

The frozen R13 replay archive is distributed in the original R31 source ZIP
(the upstream file is named `R31_09-BioGPU_v2_20261210.zip`). The nested
archive is retained byte-for-byte and restored locally as `SyCoRe.zip`.
The restore script verifies the outer source ZIP and the nested archive
against fixed SHA-256 digests and byte counts before use. The manifest records
the nested archive under its current neutral filename. The original upstream
member name is retained in the extraction command solely to identify the
exact archived member; it does not define the current project's identity.

Unrelated spatial-expression pilots, editorial drafts and redundant outputs
are omitted. The input manifest retains byte sizes, hashes and modes.
Internal storage paths and Drive identifiers are excluded from the manifest.
No numerical tolerances or scientific kernels are changed by this packaging
cleanup. Source identifiers inside receipts refer to upstream snapshots.
Record the current Git revision separately.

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
