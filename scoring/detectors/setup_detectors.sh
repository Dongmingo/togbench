#!/usr/bin/env bash
# Build the three Det4 detector environments (one venv each) under $DET_ROOT.
#   DET_ROOT=~/togbench_detectors bash scoring/detectors/setup_detectors.sh
# Needs: python3.11 and python3.9, git, an NVIDIA driver for CUDA 13 (Dome-DETR wheel is cu130), and nvcc 12.x + gcc
# for the DQ-DETR deformable-attention op. The fine-tuned weights come from weights/download.sh.
set -eu
DET_ROOT=${DET_ROOT:?set DET_ROOT}
CUDA_ARCH=${TORCH_CUDA_ARCH_LIST:-"8.0;9.0"}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$DET_ROOT"; cd "$DET_ROOT"

echo "### YOLO26x (ultralytics)"
python3.11 -m venv yolo26x/.venv
yolo26x/.venv/bin/pip install -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
yolo26x/.venv/bin/pip install -q -r "$HERE/requirements_yolo26x.txt"

echo "### Dome-DETR"
[ -d dome/Dome-DETR ] || git clone -q https://github.com/RicePasteM/Dome-DETR dome/Dome-DETR
git -C dome/Dome-DETR checkout -q fba795c9aa18fac2c08324408061597d81737779
python3.11 -m venv dome/.venv
dome/.venv/bin/pip install -q torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130   # the paper env (needs a driver for CUDA 13)
dome/.venv/bin/pip install -q -r "$HERE/requirements_dome.txt"
# The AI-TOD config does not use the deformable op at inference (HybridEncoder.use_deformable=False).

echo "### DQ-DETR"
[ -d dqdetr/dq-detr ] || git clone -q https://github.com/hoiliu-0801/dq-detr dqdetr/dq-detr
git -C dqdetr/dq-detr checkout -q 6c7b0290bbe43c56d9c289392d086d07b06bba65
python3.9 -m venv dqdetr/.venv
dqdetr/.venv/bin/pip install -q pip wheel "setuptools<70"
# pure-Python torch deps from PyPI first: the cu124 index only has an sdist of typing_extensions
dqdetr/.venv/bin/pip install -q typing-extensions filelock sympy networkx jinja2 fsspec
dqdetr/.venv/bin/pip install -q torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
dqdetr/.venv/bin/pip install -q --no-build-isolation -r "$HERE/requirements_dqdetr.txt"
( cd dqdetr/dq-detr/models/dqdetr/ops && TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" ../../../../.venv/bin/python setup.py build install )

yolo26x/.venv/bin/python -c "import ultralytics; print('yolo26x ok', ultralytics.__version__)"
dome/.venv/bin/python -c "import torch; print('dome ok', torch.__version__)"
dqdetr/.venv/bin/python -c "import torch, MultiScaleDeformableAttention; print('dqdetr ok', torch.__version__)"
