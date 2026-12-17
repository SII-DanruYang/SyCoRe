#!/usr/bin/env bash
# Restore and verify the frozen R13 input archive from its source distribution.
set -euo pipefail
data_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/data" && pwd)
cd -- "$data_dir"
file=SyCoRe.zip
expected_bytes=13908099
expected_sha=29c705552692406edf714d11923159919e703b94d1c3e61215feef38239a4a31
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
# Prefer a user-supplied source archive; otherwise download the immutable
# source bundle from the project's shared Drive distribution.
if [[ -n ${SYCORE_SOURCE_ARCHIVE:-} ]]; then
  cp -- "$SYCORE_SOURCE_ARCHIVE" "$outer"
else
  if ! command -v gdown >/dev/null 2>&1; then
    echo "Missing gdown. Install it with: python3 -m pip install gdown" >&2
    echo "Alternatively set SYCORE_SOURCE_ARCHIVE to the downloaded R31 source ZIP." >&2
    exit 1
  fi
  gdown --fuzzy "https://drive.google.com/file/d/1xDxTXv8FDv-bT0nx2KvS7Yta2c8zWBKH/view" -O "$outer"
fi
# The outer source distribution has a fixed digest and contains the exact
# frozen R13 archive as a nested member. Never substitute a similarly named ZIP.
outer_sha=84dc771c583f620cc0c7532e27b7da577cc7a6098d2dd7a48fdca4715723872c
printf '%s  %s\n' "$outer_sha" "$outer" | sha256sum --check -
unzip -p "$outer" biogpu-r13-3a272de-repro.zip > "$tmp"
actual_bytes=$(wc -c < "$tmp" | tr -d ' ')
if [[ $actual_bytes != "$expected_bytes" ]]; then
  echo "Nested SyCoRe archive size mismatch: expected $expected_bytes, found $actual_bytes." >&2
  exit 1
fi
printf '%s  %s\n' "$expected_sha" "$tmp" | sha256sum --check -
mv -- "$tmp" "$file"
echo "Verified $file ($expected_bytes bytes; SHA-256 $expected_sha)."
