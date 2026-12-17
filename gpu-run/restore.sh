#!/usr/bin/env bash
# Reassemble the frozen archive atomically before native or Docker execution.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/data"
file=SyCoRe.zip
if [[ -f $file ]]; then exit 0; fi
tmp=$(mktemp "./$file.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
cat "$file.part00" "$file.part01" > "$tmp"
expected_bytes=$(awk -F '\t' -v name="$file" '$1==name {print $2}' MANIFEST.tsv)
actual_bytes=$(wc -c < "$tmp" | tr -d ' ')
if [[ -z $expected_bytes || $actual_bytes != "$expected_bytes" ]]; then
  echo "Incomplete archive: expected ${expected_bytes:-unknown} bytes, found $actual_bytes. Restore the original split archive before running SyCoRe." >&2
  exit 1
fi
expected=$(awk -F '\t' -v name="$file" '$1==name {print $3}' MANIFEST.tsv)
printf '%s  %s\n' "$expected" "$tmp" | sha256sum --check -
mv -- "$tmp" "$file"
