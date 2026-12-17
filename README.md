# TOGBench: Benchmarking and Improving Tiny-Object Generation Fidelity in Aerial Imagery

**Chanhwi Jeong\*, Dongmin You\*, Seungwook Kim** (GenGenAI, South Korea) — WACV 2027
\* equal contribution

[Project page](https://dongmingo.github.io/togbench/) · [Paper (arXiv)](https://arxiv.org/abs/2611.23840) · [Weights on Hugging Face](https://huggingface.co/Dongmingo/togbench)

## Abstract

Advances in deep generative models now enable the synthesis of realistic imagery. However, aerial
imagery is dominated by tiny objects, such as vehicles, ships, and aircraft, which occupy only a few
pixels owing to the overhead, wide-area nature of aerial imaging. Existing generative models struggle
substantially more with tiny objects than with larger ones. This limitation has been overlooked, as
prior work on generative evaluation emphasizes prompt following or human preference rather than
whether small objects are rendered faithfully. To address this gap, we introduce TOGBench, a
quantitative, object-level benchmark for evaluating tiny-object generation fidelity in aerial imagery.
We further propose two simple train-/inference-time techniques that improve the ability of
layout-to-image generators to render small objects, raising their performance on TOGBench.

## What is in this repository

| Directory | Contents |
|---|---|
| [`benchmark/`](benchmark/) | The 500 fixed AI-TOD-v2 test scenes (4,459 objects, 7 classes): COCO boxes, file list, image sha256, the 500 Qwen3-VL-32B-Instruct captions, the condition-mask renderer. **No images** (download AI-TOD-v2 yourself). |
| [`scoring/`](scoring/) | Det4 (presence, localization, class, size) and Appearance (DINOv3-sat kNN distance) scorers, the reference-bank builder, wrappers for the three fine-tuned detectors, and `score.sh` (one command per image set). |
| [`method/`](method/) | Layout-Weighted Loss training and CLAG (Condition-Layout Attention Gain) inference for FLUX.1-dev + OminiControl, plus the generation script used for the paper's sets. |
| [`weights/`](weights/) | Download script and checksums for the two generator LoRAs and the three detectors (hosted on the Hugging Face Hub). |

## Results (paper Table 1)

FLUX.1-dev + OminiControl on the 500 TOGBench layouts. Mean over five generation seeds (± sd for the two headline scores).
Axis columns are severities (0 = as good as real, lower is better). Det4: higher is better. Appearance: distance to real objects, lower is better (real-vs-real floor 0.825).

| Method | Pres. ↓ | Loc. ↓ | Class ↓ | Size ↓ | **Det4 ↑** | **Appearance ↓** |
|---|---|---|---|---|---|---|
| FLUX.1-dev (text-only) | 0.969 | 0.775 | 0.672 | 0.730 | 7.62&nbsp;±&nbsp;0.42 | 1.005&nbsp;±&nbsp;0.003 |
| + layout, guidance 1.0 | 0.723 | 0.198 | 0.225 | 0.186 | 59.75&nbsp;±&nbsp;0.65 | 0.931&nbsp;±&nbsp;0.002 |
| + layout, guidance 3.5 (default) | 0.356 | 0.172 | 0.334 | 0.203 | 72.19&nbsp;±&nbsp;0.27 | 0.886&nbsp;±&nbsp;0.001 |
| + layout, guidance 6.0 | 0.372 | 0.180 | 0.354 | 0.218 | 70.66&nbsp;±&nbsp;0.87 | 0.894&nbsp;±&nbsp;0.001 |
| + layout, 2× resolution | 0.315 | 0.145 | 0.296 | 0.181 | 75.43&nbsp;±&nbsp;0.64 | 0.902&nbsp;±&nbsp;0.001 |
| Ours: CLAG | 0.304 | 0.119 | 0.174 | 0.144 | 80.14&nbsp;±&nbsp;1.00 | 0.885&nbsp;±&nbsp;0.001 |
| Ours: LWL | 0.188 | 0.135 | 0.089 | 0.141 | 81.14&nbsp;±&nbsp;0.63 | 0.887&nbsp;±&nbsp;0.002 |
| Ours: LWL + CLAG | 0.146 | 0.092 | 0.075 | 0.104 | **85.34&nbsp;±&nbsp;0.66** | 0.887&nbsp;±&nbsp;0.002 |

LWL = Layout-Weighted Loss (W=3). CLAG gains: x=1.5, y=1.2 alone; x=1.2, y=1.8 on the LWL checkpoint.
Det4 and Appearance are two separate scores; do not average them.

## Quickstart

```bash
pip install -r requirements.txt                      # scoring
bash weights/download.sh                             # -> weights/files/

# 1. Images: obtain AI-TOD-v2 and check the 500 benchmark scenes (benchmark/README.md)
B=$PWD/benchmark; (cd $AITOD_IMAGES && sha256sum -c $B/image_sha256.txt)

# 2. Condition masks for your generator (800x800, class-coloured boxes)
python benchmark/render_condition_masks.py --benchmark benchmark/benchmark_500.json --out masks/

# 3. Generate 500 images named <file_name>.png (ours: method/README.md), then score them:
DET_ROOT=$HOME/togbench_detectors bash scoring/detectors/setup_detectors.sh      # once
AITOD_IMAGES=<dir> DET_ROOT=$HOME/togbench_detectors WEIGHTS=weights/files \
    bash scoring/score.sh <generated_dir> <out_dir> 0
# -> <out_dir>/det4.json ["detectability_score"], <out_dir>/appearance.json ["appearance_distance"]
```

Scoring one set takes roughly 0.4 GPU-hours (three detectors plus DINOv3). The first run also
builds the Appearance reference bank (24,933 real crops) and the detector predictions on the real scenes.

Generator outputs are not bit-reproducible in bf16: rerunning the same seed changes Det4 by about
the seed standard deviation (0.3–1.0) and Appearance by about 0.001–0.002.

## Citation

```bibtex
@inproceedings{jeong2027togbench,
  title     = {TOGBench: Benchmarking and Improving Tiny-Object Generation Fidelity in Aerial Imagery},
  author    = {Jeong, Chanhwi and You, Dongmin and Kim, Seungwook},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
<!-- TODO(release): replace with the official BibTeX once the proceedings entry exists. -->

## License

The code in this repository is released under the [Apache License 2.0](LICENSE).
Benchmark annotations are a subset of AI-TOD-v2 (MIT). Weights and third-party components keep their own terms:

- **Generator LoRAs** are derivatives of FLUX.1-dev and fall under the FLUX.1 [dev] Non-Commercial License.
- **YOLO26x** weights and the `ultralytics` package are AGPL-3.0.
- **Dome-DETR** code is Apache-2.0. **DQ-DETR**'s repository has no license file; our fine-tuned checkpoint is shared for research reproduction only, with attribution (see the [model card](https://huggingface.co/Dongmingo/togbench)), and we have [asked the authors](https://github.com/hoiliu-0801/DQ-DETR/issues/43) to clarify the license.
- **DINOv3-sat** (`facebook/dinov3-vitl16-pretrain-sat493m`) is downloaded from the Hugging Face Hub under Meta's DINOv3 license; accept it there.
- **AI-TOD-v2 images** are not redistributed; they come from xView, DOTA, VisDrone, DIOR and Airbus Ship under their own terms. This repository ships only scene lists, box annotations, checksums and captions.
- The CLAG patch modifies OminiControl (Apache-2.0); the training files run on OminiControl (Apache-2.0).

## Acknowledgement

This research was supported by the MSIT (Ministry of Science and ICT), Korea, under the Defense ICT
Innovation Technology program (RS-2026-25539289) supervised by the IITP (Institute of Information &
Communications Technology Planning & Evaluation). We build on
[OminiControl](https://github.com/Yuanshi9815/OminiControl), [FLUX.1](https://github.com/black-forest-labs/flux),
[AI-TOD](https://github.com/jwwangchn/AI-TOD), [DINOv3](https://github.com/facebookresearch/dinov3),
[Ultralytics](https://github.com/ultralytics/ultralytics), [Dome-DETR](https://github.com/RicePasteM/Dome-DETR)
and [DQ-DETR](https://github.com/hoiliu-0801/dq-detr).
