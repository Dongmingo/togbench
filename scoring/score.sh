#!/usr/bin/env bash
# Score one set of 500 generated images on TOGBench (Det4 + Appearance).
#
#   AITOD_IMAGES=<AI-TOD-v2 test images> DET_ROOT=<from setup_detectors.sh> \
#   WEIGHTS=<from weights/download.sh> bash scoring/score.sh <gen_dir> <out_dir> [gpu]
#
# <gen_dir> holds <file_name>.png for all 500 scenes. Writes <out_dir>/det4.json and
# <out_dir>/appearance.json. Real-image predictions (the Det4 anchor) are computed once and
# cached in $DET_ROOT/real_preds; the Appearance reference bank is built once into
# scoring/reference/reference_features.npz. Detectors save at conf 0.001; the scorer applies tau=0.3.
set -euo pipefail
GEN=$(cd "${1:?gen dir}" && pwd); OUT=${2:?out dir}; GPU=${3:-0}
: "${AITOD_IMAGES:?}" "${DET_ROOT:?}" "${WEIGHTS:?}"
PY=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd); BENCH=$HERE/../benchmark
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)

n=$(ls "$GEN" | grep -c '\.png$' || true)
[ "$n" -eq 500 ] || { echo "expected 500 PNGs in $GEN, found $n"; exit 1; }

detect () {  # detect <image dir> <preds root>
  local src=$1 dst=$2
  [ -f "$dst/yolo26x/predictions.json" ] || CUDA_VISIBLE_DEVICES=$GPU "$DET_ROOT/yolo26x/.venv/bin/python" \
      "$HERE/detectors/yolo26x_infer.py" --weights "$WEIGHTS/aitod_yolo26x_best.pt" \
      --source "$src" --out "$dst/yolo26x" --conf 0.001 --device 0
  [ -f "$dst/dome/predictions.json" ] || ( cd "$DET_ROOT/dome/Dome-DETR" && CUDA_VISIBLE_DEVICES=$GPU \
      "$DET_ROOT/dome/.venv/bin/python" "$HERE/detectors/dome_infer.py" --repo . \
      --weights "$WEIGHTS/aitod_dome_last.pth" --source "$src" --out "$dst/dome" --conf 0.001 --device 0 )
  [ -f "$dst/dqdetr/predictions.json" ] || ( cd "$DET_ROOT/dqdetr/dq-detr" && CUDA_VISIBLE_DEVICES=$GPU \
      "$DET_ROOT/dqdetr/.venv/bin/python" "$HERE/detectors/dqdetr_infer.py" --repo . \
      --weights "$WEIGHTS/aitod_dqdetr_checkpoint.pth" --source "$src" --out "$dst/dqdetr" --conf 0.001 --device 0 )
}

# 1) real anchor: detectors on the 500 real scenes (once)
REAL=$DET_ROOT/real500; mkdir -p "$REAL"
while read -r s; do ln -sf "$(cd "$AITOD_IMAGES" && pwd)/$s.png" "$REAL/$s.png"; done < "$BENCH/benchmark_500_stems.txt"
detect "$REAL" "$DET_ROOT/real_preds"

# 2) generated set
detect "$GEN" "$OUT/preds"
$PY "$HERE/compute_detectability.py" --gt "$BENCH/benchmark_500.json" \
    --gen-preds "$OUT/preds" --real-preds "$DET_ROOT/real_preds" --out "$OUT/det4.json"

# 3) Appearance
REF=$HERE/reference
[ -f "$REF/reference_features.npz" ] || CUDA_VISIBLE_DEVICES=$GPU $PY "$REF/build_reference.py" --images "$AITOD_IMAGES"
CUDA_VISIBLE_DEVICES=$GPU $PY "$HERE/compute_appearance.py" --gen-images "$GEN" \
    --benchmark "$BENCH/benchmark_500.json" --reference "$REF/reference_features.npz" \
    --floor "$REF/real_floor.json" --out "$OUT/appearance.json" --device cuda:0

$PY -c "import json,sys; d=json.load(open(sys.argv[1])); a=json.load(open(sys.argv[2])); print(f'Det4 {d[\"detectability_score\"]:.2f}  Appearance {a[\"appearance_distance\"]:.4f} (real floor {a[\"real_floor\"]})')" "$OUT/det4.json" "$OUT/appearance.json"
