#!/usr/bin/env bash
# Restore and verify the frozen SyCoRe replay input from its source distribution.
set -euo pipefail
data_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/data" && pwd)
cd -- "$data_dir"
file=SyCoRe.zip
expected_bytes=13908099
expected_sha=29c705552692406edf714d11923159919e703b94d1c3e61215feef38239a4a31
outer_sha=84dc771c583f620cc0c7532e27b7da577cc7a6098d2dd7a48fdca4715723872c
if [[ -f $file ]]; then
  actual=$(sha256sum "$file" | awk '{print $1}')
  if [[ $actual == "$expected_sha" ]]; then exit 0; fi
  echo "Existing $file failed SHA-256 verification; refusing to use it." >&2
  exit 1
fi
tmp=$(mktemp "./$file.XXXXXX")
outer=$(mktemp "./SyCoRe-source.XXXXXX.zip")
cleanup() { rm -f -- "$tmp" "$outer"; }
trap cleanup EXIT
if [[ -n ${SYCORE_SOURCE_ARCHIVE:-} ]]; then
  cp -- "$SYCORE_SOURCE_ARCHIVE" "$outer"
else
  if ! command -v gdown >/dev/null 2>&1; then
    echo "Missing gdown. Install it with: python3 -m pip install gdown" >&2
    echo "Alternatively set SYCORE_SOURCE_ARCHIVE to the original source ZIP." >&2
    exit 1
  fi
  gdown --fuzzy "https://drive.google.com/file/d/1xDxTXv8FDv-bT0nx2KvS7Yta2c8zWBKH/view" -O "$outer"
fi
printf '%s  %s\n' "$outer_sha" "$outer" | sha256sum --check -
# Identify the exact nested archive by its content digest, not by its historical filename.
python3 - "$outer" "$tmp" "$expected_sha" <<'PY'
import hashlib
import pathlib
import sys
import zipfile

source, destination, expected = sys.argv[1:]
matches = []
with zipfile.ZipFile(source) as bundle:
    for member in bundle.namelist():
        if member.lower().endswith(".zip"):
            payload = bundle.read(member)
            if hashlib.sha256(payload).hexdigest() == expected:
                matches.append(payload)
if len(matches) != 1:
    raise SystemExit(f"Expected exactly one nested SyCoRe archive matching SHA-256; found {len(matches)}")
pathlib.Path(destination).write_bytes(matches[0])
PY
actual_bytes=$(wc -c < "$tmp" | tr -d ' ')
if [[ $actual_bytes != "$expected_bytes" ]]; then
  echo "SyCoRe archive size mismatch: expected $expected_bytes, found $actual_bytes." >&2
  exit 1
fi
printf '%s  %s\n' "$expected_sha" "$tmp" | sha256sum --check -
mv -- "$tmp" "$file"
echo "Verified $file ($expected_bytes bytes; SHA-256 $expected_sha)."
