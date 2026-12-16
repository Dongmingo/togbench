# Method: Layout-Weighted Loss and CLAG

Generator: FLUX.1-dev with an OminiControl LoRA (rank 4, alpha 4, Gaussian init, 14.5 M trainable
parameters) that reads the class-coloured box mask as a condition token stream.
Training at 768×768, inference at 800×800, 28 steps, guidance 3.5.

```bash
pip install -r method/requirements.txt     # FLUX.1-dev is gated: accept its license and `hf auth login`
```

## CLAG (inference, training-free)

CLAG adds two biases to the joint-attention logits of every block at every step (paper Eq. 15):

- **condition gain x**: `+log x` on all condition keys for text and image queries, and on text and
  image keys for condition queries;
- **sub-token cell gain y**: `+log y` on the condition keys of the 16×16 px cells that hold a box whose
  longer side is under 16 px, for image queries only. A sub-token cell thus gets `log x + log y`.

`clag/clag.patch` adds this to OminiControl's original FLUX code (`src/flux`). It also moves two
`diffusers` imports so the code runs on current `diffusers`.

```bash
git clone https://github.com/Yuanshi9815/OminiControl omini && cd omini
git checkout 1e064d5      # last commit with src/flux; has the condition gain ("condition_scale")
git apply ../method/clag/clag.patch && cd ..
python benchmark/render_condition_masks.py --benchmark benchmark/benchmark_500.json --out masks/
```

Generate the four paper rows (repeat with `--seed 43 … 46` for the five-seed means):

```bash
G="python method/generate.py --omini omini --masks masks"
W=weights/files
CUDA_VISIBLE_DEVICES=0 $G --ckpt $W/TOGBENCH_baseline_omini_step9000.safetensors                 --out gen/base_s42      --seed 42
CUDA_VISIBLE_DEVICES=0 $G --ckpt $W/TOGBENCH_baseline_omini_step9000.safetensors --x 1.5 --y 1.2 --out gen/clag_s42      --seed 42
CUDA_VISIBLE_DEVICES=0 $G --ckpt $W/TOGBENCH_lwl_w3_omini_step9000.safetensors                   --out gen/lwl_s42       --seed 42
CUDA_VISIBLE_DEVICES=0 $G --ckpt $W/TOGBENCH_lwl_w3_omini_step9000.safetensors   --x 1.2 --y 1.8 --out gen/lwl_clag_s42  --seed 42
```

**Note on the scope of y.** The runs behind Tables 1–2 added y to the sub-token columns for text *and* image
queries; the paper (and this patch) apply it to image queries only. Re-running the selected baseline cell
(x=1.5, y=1.2, seed 42) both ways with this code gives Det4 80.88 (image only) vs 80.77 (text + image) and
Appearance 0.8840 vs 0.8837, against 80.96 / 0.8838 for the original run; the difference is within seed noise
(sd 1.0 Det4, 0.002 Appearance). To match the original runs exactly, change the row slice in `src/flux/block.py`
from `[-2 * condition_n : -condition_n, ...]` to `[:-condition_n, ...]`.

The noise for scene `idx` is `torch.Generator("cpu").manual_seed(seed * 100000 + idx)` with `idx` the
line in `benchmark/benchmark_500_stems.txt`, so CLAG reuses the baseline noise (paired comparison).
Several GPUs can share one `--out`; finished images are skipped. One 500-image set takes about
1.5 h on one H100/H200-class GPU. Score each set with `scoring/score.sh`.

Table 2 sweeps x, y ∈ {1.0, 1.2, 1.5, 1.8, 2.0} at seed 42 on both checkpoints.
The guidance rows of Table 1 use `--guidance 1.0` / `6.0`; the 2× row renders masks with `--size 1600`,
generates with `--size 1600` and downsizes to 800 (LANCZOS).

## Layout-Weighted Loss (training)

The loss weights every latent token covered by a layout box by W and renormalises (paper Eqs. 12–13):

```
L = Σ_u w(u) ||ε_u − ε̂_u||² / Σ_u w(u),   w(u) = W if a box intersects token u, else 1
```

on FLUX's 16 px token grid (48×48 at 768 px), no dilation. W = 1 is the baseline loss; the paper uses W = 3.
The files in `lwl/` run on OminiControl's training code:

```bash
git clone https://github.com/Yuanshi9815/OminiControl omini-train && cd omini-train
git checkout 54913bc      # training code the paper's runs used (omini/train_flux/trainer.py)
cp ../method/lwl/omini/train_flux/*.py omini/train_flux/
cp -r ../method/lwl/configs ../method/lwl/run_train.py .
python ../method/lwl/prepare_train_data.py --ann <aitodv2_wo_xview_train.json> \
    --images <AI-TOD train images> --out data
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. OMINI_CONFIG=configs/lwl_w3.yaml \
    python run_train.py omini.train_flux.train_aitod_roiw
# -> runs/lwl_w3/<timestamp>/ckpt/9000/default.safetensors
# baseline: OMINI_CONFIG=configs/baseline.yaml python run_train.py omini.train_flux.train_aitod_bbox
```

Training data: AI-TOD-v2 train split without xView (7,510 images, all 8 AI-TOD classes including
wind-mill), the class-coloured masks written by `prepare_train_data.py`, and the captions in
`lwl/captions_train.jsonl` (Qwen3-VL-32B-Instruct, one per image).
Optimizer Prodigy (lr 1, weight decay 0.01, bias correction, safeguard warm-up), batch 4, no gradient
accumulation, gradient checkpointing, bf16, gradient clipping 0.5 (trainer default), checkpoint at step 9000.
Training is not seeded; the paper's runs used one A100 80GB (about 4.5 s/step on an H200).
Set `WANDB_API_KEY` to log to Weights & Biases; otherwise nothing is logged online.
