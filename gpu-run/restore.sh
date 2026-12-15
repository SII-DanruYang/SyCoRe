#!/usr/bin/env bash
# Reassemble the frozen archive atomically before native or Docker execution.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/data"
file=biogpu-r13-repro.zip
if [[ -f $file ]]; then exit 0; fi
tmp=$(mktemp "./$file.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat "$file.part00" "$file.part01" > "$tmp"
expected=$(awk -F '\t' -v name="$file" '$1==name {print $3}' MANIFEST.tsv)
printf '%s  %s\n' "$expected" "$tmp" | sha256sum --check -
mv -- "$tmp" "$file"
