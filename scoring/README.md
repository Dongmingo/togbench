# Scoring

`score.sh` runs everything for one image set; the pieces can also be run alone.

## Det4 (Detectability)

```bash
python scoring/compute_detectability.py --gt benchmark/benchmark_500.json \
    --gen-preds <root>/  --real-preds <root_real>/  --out det4.json
```

Each root holds `yolo26x/predictions.json`, `dome/predictions.json`, `dqdetr/predictions.json`:
a list of `{"image": <file_name>, "category_id": int, "bbox": [x, y, w, h], "score": float}`.
The real root is the same three detectors run on the 500 real scenes (the anchor).

| Paper symbol | Value | Code |
|---|---|---|
| confidence τ | 0.3 | `CONF` |
| match radius κ (× √box area) | 1 | `K_DIST` |
| size tolerance η (on √(A_det/A_box)) | 1.3 | `BIG`, `SMALL` |
| severity clamp σ | 1.5 | `CLIP` |
| power mean p (axes, then classes) | 2 | `P` |
| min. matched detections for loc/class/size | 50 | `MIN_N` |

Matching is class-agnostic and greedy by centre distance; each detection is used once.
Axes are pooled over the three detectors. Output: `detectability_score` (0–100, higher is better) and
per-class `detectability`, `axes` (severities) and `worst_axis`.

## Appearance

```bash
python scoring/reference/build_reference.py --images <AI-TOD test images>      # once
python scoring/compute_appearance.py --gen-images <dir> --benchmark benchmark/benchmark_500.json \
    --reference scoring/reference/reference_features.npz --floor scoring/reference/real_floor.json \
    --out appearance.json
```

Each valid box (min side ≥ 4 px, aspect ≤ 3, ≥ 4 px from the border) is cropped from the generated
image with context factor 1.8 (min. 28 px), resized to 224, and embedded with
`facebook/dinov3-vitl16-pretrain-sat493m` at 32 and 48 px (CLS token, each L2-normalised,
concatenated, renormalised). The score of a crop is its mean L2 distance to the k = 25 nearest real crops
of the same class in the reference bank (24,933 crops listed in `reference/reference_manifest.json`).
Output: `appearance_distance` (mean over crops, then over classes; lower is better), with
`real_floor` = 0.825 (the 500 real scenes scored the same way).

`reference/reference_sha256.txt` checks the manifest and floor. The feature file itself depends on
the GPU and library stack at fp16 precision; kNN distances are robust to that.
DINOv3-sat is gated on the Hugging Face Hub: accept its license and log in (`hf auth login`) first.

## Detectors

`detectors/setup_detectors.sh` builds one venv per detector and clones Dome-DETR and DQ-DETR at the
commits used for the paper. The wrappers `detectors/{yolo26x,dome,dqdetr}_infer.py` write
`predictions.json`; `score.sh` calls them with `--conf 0.001` (the scorer applies τ = 0.3).

| Detector | Code | Python / torch |
|---|---|---|
| YOLO26x | `ultralytics==8.4.62` | 3.11 / 2.11 (cu128) |
| Dome-DETR (Dome-S, AI-TOD config) | RicePasteM/Dome-DETR @ `fba795c` | 3.11 / 2.12 (cu128) |
| DQ-DETR (5-scale) | hoiliu-0801/dq-detr @ `6c7b029` | 3.9 / 2.4 (cu124), compiled deformable-attention op |

Detector predictions rebuilt this way agreed with the paper's at 99.7–100% and gave Det4 72.46
against the recorded 72.52 on the same images.
