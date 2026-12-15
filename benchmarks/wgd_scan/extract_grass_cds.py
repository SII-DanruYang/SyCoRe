"""Extract a named taxon's archived, aligned coding sequences and family IDs."""
import argparse
from io import BytesIO
from pathlib import Path
import tarfile


def extract(archive, taxa, out):
    expected = set(taxa)
    seen = {}
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as outer, (out / "old_family.tsv").open("w") as families:
        families.write("sequence\tfamily\ttaxon\n")
        for member in outer:
            if not member.isfile() or not member.name.endswith(".tgz"):
                continue
            family = Path(member.name).name.split(".")[0]
            with tarfile.open(fileobj=BytesIO(outer.extractfile(member).read()), mode="r:gz") as nested:
                for fasta in nested:
                    if not fasta.isfile() or not fasta.name.endswith(".fa"):
                        continue
                    identifier = None
                    residues = []
                    rows = nested.extractfile(fasta).read().splitlines() + [b">_"]
                    for line in rows:
                        if line.startswith(b">"):
                            if identifier is not None:
                                sequence = b"".join(residues).replace(b"-", b"").replace(b"?", b"N").upper()
                                if sequence:
                                    if identifier in seen:
                                        raise ValueError(f"Sequence occurs more than once: {identifier}")
                                    seen[identifier] = (taxon, sequence)
                                    families.write(f"{identifier}\t{family}\t{taxon}\n")
                            identifier = line[1:].split()[0].decode()
                            taxon = identifier.split(".")[0]
                            identifier = identifier if taxon in expected else None
                            residues = []
                        elif identifier is not None:
                            residues.append(line.strip())
    for taxon in taxa:
        with (out / f"{taxon}.fna").open("wb") as fasta:
            for identifier, (name, sequence) in seen.items():
                if name == taxon:
                    fasta.write(f">{identifier}\n".encode()+sequence+b"\n")
    return {taxon: sum(name == taxon for name, _ in seen.values()) for taxon in taxa}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("taxa", nargs="+")
    args = p.parse_args()
    print(extract(args.archive, args.taxa, args.out))
