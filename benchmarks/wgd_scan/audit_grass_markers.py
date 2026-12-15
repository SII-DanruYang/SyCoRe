"""Measure occupancy in the 166 published Poaceae dating alignments."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tarfile

from Bio import SeqIO


def records(archive):
    with tarfile.open(archive, mode="r|gz") as outer:
        for entry in outer:
            if not entry.isfile() or Path(entry.name).name.startswith("._"):
                continue
            data = outer.extractfile(entry).read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as inner:
                for alignment in inner:
                    if not alignment.isfile() or Path(alignment.name).name.startswith("._"):
                        continue
                    yield list(SeqIO.parse(io.StringIO(inner.extractfile(alignment).read().decode()), "fasta"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("counts", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.counts.open(newline="") as handle:
        names = csv.DictReader(handle, delimiter="\t").fieldnames[1:]
    panel = set(names)
    occupancy = Counter()
    coverage_half = Counter()
    total = 0
    for aligned in records(args.archive):
        length = {
            sequence.id.split(".", 1)[0]: len(sequence.seq.replace("-", "").replace("?", "").replace("N", ""))
            for sequence in aligned
        }
        if len(length) != len(aligned):
            raise ValueError("Marker alignment has repeated taxa")
        if not length:
            raise ValueError("Empty marker alignment")
        longest = max(length.values())
        occupancy.update(name for name, n in length.items() if name in panel and n > 0)
        coverage_half.update(name for name, n in length.items() if name in panel and n >= longest / 2)
        total += 1
    args.out.write_text(json.dumps({
        "markers": total, "taxa": {
            name: {"represented": occupancy[name], "at_least_half_longest_sequence": coverage_half[name]}
            for name in sorted(names)
        },
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
