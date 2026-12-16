#!/usr/bin/env python3
"""TOGBench Appearance score (paper Sec. 4.3, Eq. 11).

Score a generator's outputs on the 500-image benchmark:
  for every valid GT object, crop it (context-padded, 224) from the GENERATED image, extract
  DINOv3-sat multiscale features (32+48px), and take the mean distance to its k=25 nearest REAL
  crops of the same class in the frozen reference (reference_features.npz). Lower = closer to real.

Usage:
  python compute_appearance.py --gen-images <dir of generated <file_name>.png> \
      --benchmark benchmark_500.json --reference reference_features.npz [--out scores.json]

Requires: torch, transformers, Pillow, numpy. Same crop protocol + feature config as build_reference.py.
"""
import os, sys, json, argparse
import numpy as np
from PIL import Image
import torch, torch.nn.functional as Fnn

CLASSES = ["airplane","bridge","storage-tank","ship","swimming-pool","vehicle","person"]
MODEL_ID = "facebook/dinov3-vitl16-pretrain-sat493m"
SIZES = [32, 48]; K = 25; CTX = 1.8; MINCROP = 28; IMG_SIZE = 800


def valid_box(x, y, w, h, W, H, margin=4, max_ar=3.0, min_side=4):
    if min(w, h) < min_side: return False
    if max(w, h) / max(min(w, h), 1) > max_ar: return False
    if x < margin or y < margin or x + w > W - margin or y + h > H - margin: return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-images", required=True, help="dir with the generated <file_name> for the 500 benchmark scenes")
    ap.add_argument("--benchmark", required=True, help="benchmark_500.json (COCO)")
    ap.add_argument("--reference", required=True, help="reference_features.npz")
    ap.add_argument("--floor", default=None, help="real_floor.json (per-class real-real baseline); enables real_floor + gap_above_floor in the output")
    ap.add_argument("--out", default="appearance_scores.json")
    ap.add_argument("--device", default="cuda:0")
    A = ap.parse_args()

    j = json.load(open(A.benchmark)); by = {im["id"]: im for im in j["images"]}; fn = {im["id"]: im["file_name"] for im in j["images"]}
    ref = np.load(A.reference, allow_pickle=True); Rfeat = ref["features"].astype(np.float32); Rcat = ref["category"]

    # collect valid GT objects to score
    objs = {}
    for a in j["annotations"]:
        m = by[a["image_id"]]; x, y, w, h = a["bbox"]
        if valid_box(x, y, w, h, m["width"], m["height"]):
            objs.setdefault(fn[a["image_id"]], []).append((a["category_id"], [x, y, w, h], m["width"], m["height"]))

    from transformers import AutoModel, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(A.device).eval()
    mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1); std = torch.tensor(proc.image_std).view(1, 3, 1, 1)

    @torch.no_grad()
    def feats(a, S, bs=256):
        out = []
        for i in range(0, len(a), bs):
            t = torch.from_numpy(a[i:i+bs]).float().permute(0, 3, 1, 2) / 255.0
            t = Fnn.interpolate(t, size=(S, S), mode="bicubic", align_corners=False)
            t = ((t - mean) / std).to(A.device, torch.float16)
            out.append(model(pixel_values=t).last_hidden_state[:, 0].float().cpu())
        return torch.cat(out)
    def l2n(x): return x / (x.norm(dim=1, keepdim=True) + 1e-8)

    crops, cats, miss = [], [], 0
    for file_name, olist in objs.items():
        p = os.path.join(A.gen_images, file_name)
        if not os.path.exists(p): miss += len(olist); continue
        im = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        for cat, (x, y, w, h), W, H in olist:
            scx = IMG_SIZE/float(W); scy = IMG_SIZE/float(H)
            cx, cy = (x+w/2)*scx, (y+h/2)*scy; half = max(max(w*scx, h*scy)*CTX/2, MINCROP/2)
            b = (max(0, cx-half), max(0, cy-half), min(IMG_SIZE, cx+half), min(IMG_SIZE, cy+half))
            crops.append(np.asarray(im.crop(b).resize((224, 224), Image.LANCZOS), dtype=np.uint8)); cats.append(cat)
    if miss: print(f"WARNING: {miss} objects skipped (missing generated image)", flush=True)
    crops = np.stack(crops); cats = np.array(cats)
    G = l2n(torch.cat([l2n(feats(crops, S)) for S in SIZES], dim=1)).to(A.device)   # [M,2048]

    floor = None
    if A.floor:
        fj = json.load(open(A.floor))["per_class"]
        floor = {k: v["appearance_dist"] for k, v in fj.items()}

    per = {}
    Rt = torch.from_numpy(Rfeat)
    for c in range(7):
        gi = np.where(cats == c)[0]
        if len(gi) == 0: continue
        Rc = Rt[Rcat == c].to(A.device)
        if len(Rc) < K: continue
        d = torch.cdist(G[gi], Rc)
        s = d.topk(K, dim=1, largest=False).values.mean(1).cpu().numpy()
        dist = round(float(s.mean()), 4)
        rec = {"n": int(len(gi)), "appearance_dist": dist}
        if floor is not None and CLASSES[c] in floor:
            fl = floor[CLASSES[c]]                              # per-class real-real floor
            rec["floor"] = fl
            rec["gap_above_floor"] = round(dist - fl, 4)        # 0 = as close to real as real is; >0 = worse
        per[CLASSES[c]] = rec
    macro_dist = round(float(np.mean([v["appearance_dist"] for v in per.values()])), 4)
    # Appearance is reported as the RAW distance (LOWER = better); no 0-100 scaling. The real-real floor
    # is reported alongside as the "as-good-as-real" reference (a generator cannot really beat it).
    out = {"metric": "DINOv3-sat multiscale(32+48) kNN-%d dist-to-real (LOWER is better)" % K,
           "reference": os.path.basename(A.reference), "per_class": per,
           "appearance_distance": macro_dist}   # headline: macro mean distance, lower=better
    if floor is not None:
        fl_macro = round(float(np.mean([v["floor"] for v in per.values() if "floor" in v])), 4)
        out["real_floor"] = fl_macro
        out["gap_above_floor"] = round(macro_dist - fl_macro, 4)
    json.dump(out, open(A.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
