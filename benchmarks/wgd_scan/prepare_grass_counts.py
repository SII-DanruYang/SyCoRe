"""Extract observed copy counts from the published Poaceae gene-tree archive."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import tarfile

from Bio import Phylo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dated_tree", type=Path, help="Grass.time.tree in NEXUS format")
    parser.add_argument("gene_trees", type=Path, help="TreeFiles.tgz for the 52-taxon analysis")
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-observed", type=int, default=40)
    args = parser.parse_args()
    tree = Phylo.read(args.dated_tree, "nexus")
    families = {}
    with tarfile.open(args.gene_trees, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            family = Path(member.name).name.split(".", 1)[0]
            raw = archive.extractfile(member).read().decode()
            genes = re.findall(r"[(,]([^():;,]+):", raw)
            if not genes or len(genes) != len(set(genes)) or any("." not in gene for gene in genes):
                raise ValueError(f"Unexpected tip names in {member.name}")
            if family in families:
                raise ValueError(f"Duplicate gene family {family}")
            families[family] = Counter(gene.split(".", 1)[0] for gene in genes)
    observed = set().union(*families.values())
    for tip in tree.get_terminals():
        if tip.name not in observed:
            tree.prune(tip)
    taxa = [tip.name for tip in tree.get_terminals()]
    for clade in tree.find_clades():
        clade.confidence = None
        clade.comment = None
    args.out.mkdir(parents=True, exist_ok=True)
    Phylo.write(tree, args.out / "grass_dated_overlap.nwk", "newick", format_branch_length="%1.10f")
    written = 0
    with (args.out / "grass_gene_tree_counts.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["Family ID", *taxa])
        for family, counts in sorted(families.items()):
            row = [counts[name] for name in taxa]
            if sum(row) >= 2 and max(row) <= args.max_observed:
                writer.writerow([family, *row])
                written += 1
    print(f"{len(families)} input gene trees, {written} retained families, {len(taxa)} overlapping taxa")
    print(f"Samples in the gene trees outside the dated tree: {sorted(observed - set(taxa))}")


if __name__ == "__main__":
    main()
