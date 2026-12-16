#!/usr/bin/env python3
"""Generate the 500 TOGBench scenes with FLUX.1-dev + OminiControl (+ CLAG).

  CUDA_VISIBLE_DEVICES=0 python method/generate.py \
      --omini <OminiControl@1e064d5 with method/clag/clag.patch applied> \
      --masks <dir from benchmark/render_condition_masks.py> \
      --ckpt  <LoRA .safetensors> --x 1.5 --y 1.2 --seed 42 --out gen/clag_s42

x = condition gain, y = sub-token cell gain (x = y = 1 is the plain baseline).
The noise for scene idx is torch.Generator("cpu").manual_seed(seed * 100000 + idx),
idx = position in benchmark_500_stems.txt, so shards, restarts and GPUs agree.
Several processes may share one --out: stems are claimed with O_EXCL.
Settings in the paper: baseline LoRA x=1.5 y=1.2; Layout-Weighted Loss LoRA x=1.2 y=1.8;
800x800, 28 steps, guidance 3.5, seeds 42-46.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "benchmark")

ap = argparse.ArgumentParser()
ap.add_argument("--omini", required=True, help="patched OminiControl checkout (see method/README.md)")
ap.add_argument("--masks", required=True, help="condition masks, <file_name>.png, 800x800")
ap.add_argument("--ckpt", required=True, help="OminiControl LoRA (.safetensors)")
ap.add_argument("--out", required=True, help="output dir, writes <file_name>.png")
ap.add_argument("--x", type=float, default=1.0, help="condition gain (1 = off)")
ap.add_argument("--y", type=float, default=1.0, help="sub-token cell gain (1 = off)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--size", type=int, default=800)
ap.add_argument("--steps", type=int, default=28)
ap.add_argument("--guidance", type=float, default=3.5)
ap.add_argument("--flux", default="black-forest-labs/FLUX.1-dev")
ap.add_argument("--benchmark", default=os.path.join(BENCH, "benchmark_500.json"))
ap.add_argument("--captions", default=os.path.join(BENCH, "benchmark_500_captions.json"))
ap.add_argument("--stems", default=os.path.join(BENCH, "benchmark_500_stems.txt"))
ap.add_argument("--limit", type=int, default=0, help="stop after N images (smoke test)")
A = ap.parse_args()

sys.path.insert(0, os.path.abspath(A.omini))
import torch
from PIL import Image
from diffusers.pipelines import FluxPipeline
from src.flux.condition import Condition
from src.flux.generate import generate

# Scene order and seed index = line number in benchmark_500_stems.txt (sorted).
bench = json.load(open(A.benchmark))
stems = [l.strip() for l in open(A.stems) if l.strip()]
by_name = {im["file_name"]: im for im in bench["images"]}
images = [by_name[s + ".png"] for s in stems]
assert len(images) == 500 and stems == sorted(stems)
boxes = {im["id"]: [] for im in images}
for a in bench["annotations"]:
    boxes[a["image_id"]].append(a)
captions = json.load(open(A.captions))

pipe = FluxPipeline.from_pretrained(A.flux, torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(A.ckpt)

claim = os.path.join(A.out, ".claim")
os.makedirs(claim, exist_ok=True)
t0, n = time.time(), 0
for idx, im in enumerate(images):
    fn = im["file_name"]
    if os.path.exists(os.path.join(A.out, fn)):
        continue
    try:
        os.close(os.open(os.path.join(claim, fn), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        continue
    mask = Image.open(os.path.join(A.masks, fn)).convert("RGB")
    assert mask.size == (A.size, A.size), f"{fn}: mask {mask.size}, expected {A.size}"
    W = im["width"]  # boxes normalised by image width: [cx, cy, w, h, cls]
    nb = [[(x + w / 2) / W, (y + h / 2) / W, w / W, h / W, a["category_id"]]
          for a in boxes[im["id"]] for x, y, w, h in [a["bbox"]]]
    res = generate(
        pipe, prompt=captions[fn]["prompt"],
        # "canny" is only a type label here; the mask is passed as the condition image.
        conditions=[Condition(condition_type="canny", condition=mask, position_delta=[0, 0])],
        height=A.size, width=A.size, guidance_scale=A.guidance, num_inference_steps=A.steps,
        generator=torch.Generator("cpu").manual_seed(A.seed * 100000 + idx),
        default_lora=True, condition_scale=A.x, cell_gain=A.y, cell_boxes=nb,
    )
    res.images[0].save(os.path.join(A.out, fn))
    n += 1
    if n % 25 == 0:
        print(f"{n} done, {(time.time() - t0) / n:.1f}s/img", flush=True)
    if A.limit and n >= A.limit:
        break
print(f"worker finished: {n} images, {len([f for f in os.listdir(A.out) if f.endswith('.png')])}/500 in {A.out}")
