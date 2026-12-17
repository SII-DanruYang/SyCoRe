# Provenance and interpretation

This SyCoRe release snapshot selects the whole-genome duplication analysis
from the verified upstream source snapshot identified by source ID `90f121d`.
The source snapshot SHA-256 is:

```
73e73b85460c89d3ed56f7ba3fbd6518b8d9f5ed8f9754432d87db9b3d5831d8
```

The frozen replay input is restored locally under the project filename
`SyCoRe.zip`. It is recovered from the original source distribution using
the distribution's immutable SHA-256 and then identified by the nested
archive's own SHA-256 and byte count. The extraction process deliberately
uses content identity rather than an upstream member filename, so historical
packaging labels do not leak into the current software interface. The
manifest records the restored archive under its current project filename.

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
