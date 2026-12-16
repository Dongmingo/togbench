#!/usr/bin/env bash
# Download the five TOGBench weights from the Hugging Face Hub and verify them.
#   bash weights/download.sh            # -> weights/files/
set -euo pipefail
HF_REPO=${HF_REPO:-Dongmingo/togbench}
HERE=$(cd "$(dirname "$0")" && pwd); DST=${1:-$HERE/files}
mkdir -p "$DST"
hf download "$HF_REPO" $(awk '{print $2}' "$HERE/SHA256SUMS") --local-dir "$DST"
( cd "$DST" && sha256sum -c "$HERE/SHA256SUMS" )
