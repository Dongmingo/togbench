#!/usr/bin/env python3
"""TOGBench Appearance reference-bank builder (deterministic, self-contained).

Rebuilds the frozen "real" feature bank the Appearance metric compares generated
crops against. It re-extracts features for EXACTLY the objects listed in the shipped
reference_manifest.json -- it does NOT re-sample the selection. The manifest (not
this script) defines which objects are in the reference; this script only turns that
fixed object list into features.

For each manifest object it:
  1. opens the object's image, resizes to 800x800, and crops a context-padded window,
  2. resizes the crop to 224 and extracts DINOv3-sat multiscale features
     (32px + 48px, each L2-normalized, concatenated, renormalized -> 2048-d).

Output (row-aligned to reference_manifest.json["objects"]):
  reference_features.npz   features [N,2048] float16 + category [N] int8 + meta

Reproducibility: identical AI-TOD images + the shipped manifest + these pinned params
=> the same crops and (up to fp16/GPU numerical jitter) the same features. The kNN
distances the metric reports are robust to that jitter.
Requires: torch, transformers, Pillow, numpy. Pin the DINOv3 checkpoint revision in production.
"""
import os, json, argparse
import numpy as np
from PIL import Image
import torch, torch.nn.functional as Fnn

CLASSES = ["airplane", "bridge", "storage-tank", "ship", "swimming-pool", "vehicle", "person"]
MODEL_ID = "facebook/dinov3-vitl16-pretrain-sat493m"
SIZES = [32, 48]          # multiscale feature-extraction sizes (locked)
CTX = 1.8                 # crop side = CTX * max(w,h)
MINCROP = 28              # min crop side (px)
IMG_SIZE = 800            # canvas the boxes are cropped in


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(here, "reference_manifest.json"),
                    help="the frozen object selection (default: the shipped reference_manifest.json)")
    ap.add_argument("--images", required=True, help="dir of AI-TOD images (must contain every file_name in the manifest)")
    ap.add_argument("--out", default=here, help="output dir for reference_features.npz")
    ap.add_argument("--device", default="cuda:0")
    A = ap.parse_args()

    man = json.load(open(A.manifest))
    objs = man["objects"]                       # [{file_name, bbox:[x,y,w,h], category_id}], order is frozen
    print(f"manifest: {len(objs)} objects, {man.get('n', len(objs))} expected", flush=True)

    # crop exactly these objects, in manifest order (group by image so each is opened once)
    by_img = {}
    for i, o in enumerate(objs):
        by_img.setdefault(o["file_name"], []).append(i)
    missing = [f for f in by_img if not os.path.exists(os.path.join(A.images, f))]
    if missing:
        raise SystemExit(f"{len(missing)} manifest image(s) not found under {A.images} "
                         f"(e.g. {missing[0]}); the reference cannot be built without them.")

    crops = [None] * len(objs)
    for file_name, idxs in by_img.items():
        orig = Image.open(os.path.join(A.images, file_name)).convert("RGB")
        W, H = orig.size                        # native size the boxes are expressed in
        im = orig.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        scx, scy = IMG_SIZE / float(W), IMG_SIZE / float(H)
        for i in idxs:
            x, y, w, h = objs[i]["bbox"]
            cx, cy = (x + w / 2) * scx, (y + h / 2) * scy
            half = max(max(w * scx, h * scy) * CTX / 2, MINCROP / 2)
            b = (max(0, cx - half), max(0, cy - half), min(IMG_SIZE, cx + half), min(IMG_SIZE, cy + half))
            crops[i] = np.asarray(im.crop(b).resize((224, 224), Image.LANCZOS), dtype=np.uint8)
    arr = np.stack(crops)                        # [N,224,224,3], aligned 1:1 with the manifest
    cats = np.array([o["category_id"] for o in objs], dtype=np.int8)

    # DINOv3-sat multiscale features (weights auto-downloaded from Hugging Face)
    from transformers import AutoModel, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(A.device).eval()
    mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1); std = torch.tensor(proc.image_std).view(1, 3, 1, 1)

    @torch.no_grad()
    def feats(a, S, bs=256):
        out = []
        for i in range(0, len(a), bs):
            t = torch.from_numpy(a[i:i + bs]).float().permute(0, 3, 1, 2) / 255.0
            t = Fnn.interpolate(t, size=(S, S), mode="bicubic", align_corners=False)
            t = ((t - mean) / std).to(A.device, torch.float16)
            out.append(model(pixel_values=t).last_hidden_state[:, 0].float().cpu())
        return torch.cat(out)

    def l2n(x): return x / (x.norm(dim=1, keepdim=True) + 1e-8)
    ms = l2n(torch.cat([l2n(feats(arr, S)) for S in SIZES], dim=1)).numpy().astype(np.float16)
    print(f"features {ms.shape}", flush=True)

    os.makedirs(A.out, exist_ok=True)
    np.savez_compressed(os.path.join(A.out, "reference_features.npz"),
                        features=ms, category=cats,
                        meta=json.dumps({"model": MODEL_ID, "sizes": SIZES, "k": 25, "dim": ms.shape[1],
                                         "classes": CLASSES}))
    import collections
    print("per-class:", dict(collections.Counter(CLASSES[c] for c in cats)), flush=True)
    print("saved reference_features.npz (row-aligned to reference_manifest.json)", flush=True)


if __name__ == "__main__":
    main()
