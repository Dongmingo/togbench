"""TOGBench detector 2/3: Dome-DETR fine-tuned on AI-TOD-v2 (wo_xview).
Needs a Dome-DETR checkout (--repo, pinned in setup_detectors.sh) + its venv.
Runs on an image or a folder and writes detections to <out>/predictions.json;
with --save-img also writes annotated images.

  python dome_infer.py --repo <Dome-DETR> --weights aitod_dome_last.pth --source <images> --out <dir> --conf 0.001

8 classes: airplane, bridge, storage-tank, ship, swimming-pool, vehicle, person, wind-mill.
Model was trained at imgsz=800 — keep it for tiny objects.

Model build / checkpoint load / forward pass follow the repo's dome_infer_coco.py.
"""
import argparse
import glob
import json
import os
import sys

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--repo", required=True, help="Dome-DETR checkout")
REPO = os.path.abspath(_pre.parse_known_args()[0].repo)
sys.path.insert(0, REPO)  # so the repo's `src` / `tools` packages resolve
from src.core import YAMLConfig

INPUT_SIZE = 800
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

# AI-TOD-v2 (wo_xview): class index == category_id (remap_mscoco_category: False, ids 0-7)
CLASS_NAMES = ["airplane", "bridge", "storage-tank", "ship",
               "swimming-pool", "vehicle", "person", "wind-mill"]


def build_model(config, resume, device):
    cfg = YAMLConfig(config, resume=resume)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ckpt = torch.load(resume, map_location="cpu")
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_sizes):
            return self.postprocessor(self.model(images), orig_sizes)

    return Model().to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Dome-DETR checkout")
    ap.add_argument("--weights", required=True, help="aitod_dome_last.pth")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "dome", "Dome-S-AITOD.yml"))
    ap.add_argument("--source", required=True, help="image file or a directory of images")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="confidence threshold")
    ap.add_argument("--device", default="0", help="'0' for GPU 0, or 'cpu'")
    ap.add_argument("--save-img", action="store_true", help="also save annotated images")
    args = ap.parse_args()

    device = "cpu" if args.device == "cpu" else f"cuda:{args.device}"

    if os.path.isdir(args.source):
        files = sorted(f for f in glob.glob(os.path.join(args.source, "*")) if f.lower().endswith(EXTS))
    else:
        files = [args.source]
    if not files:
        raise SystemExit(f"no images found in {args.source}")
    os.makedirs(args.out, exist_ok=True)

    model = build_model(args.config, args.weights, device)
    tf = T.Compose([T.Resize((INPUT_SIZE, INPUT_SIZE)), T.ToTensor()])

    draw = None
    anndir = os.path.join(args.out, "annotated")
    if args.save_img:
        from PIL import ImageDraw
        draw = ImageDraw
        os.makedirs(anndir, exist_ok=True)

    preds = []
    with torch.no_grad():
        for path in files:
            pil = Image.open(path).convert("RGB")
            w, h = pil.size
            x = tf(pil).unsqueeze(0).to(device)
            orig = torch.tensor([[w, h]]).to(device)
            labels, boxes, scores = model(x, orig)
            labels = labels[0].cpu().numpy()
            boxes = boxes[0].cpu().numpy()   # xyxy in original-image coords
            scores = scores[0].cpu().numpy()
            base = os.path.basename(path)
            kept = []
            for lb, bx, sc in zip(labels, boxes, scores):
                if sc < args.conf:
                    continue
                x1, y1, x2, y2 = bx
                c = int(lb)
                preds.append({
                    "image": base,
                    "category_id": c,
                    "category_name": CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else str(c),
                    "bbox": [round(float(x1), 2), round(float(y1), 2),
                             round(float(x2 - x1), 2), round(float(y2 - y1), 2)],  # xywh
                    "score": round(float(sc), 4),
                })
                kept.append((x1, y1, x2, y2, c, float(sc)))
            if args.save_img:
                d = draw.Draw(pil)
                for x1, y1, x2, y2, c, sc in kept:
                    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=2)
                    name = CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else str(c)
                    d.text((x1, max(0, y1 - 10)), f"{name} {sc:.2f}", fill=(255, 0, 0))
                pil.save(os.path.join(anndir, base))

    outjson = os.path.join(args.out, "predictions.json")
    json.dump(preds, open(outjson, "w"), indent=1)
    print(f"{len(preds)} detections over {len(files)} images -> {outjson}"
          + (f"  (annotated: {anndir}/)" if args.save_img else ""))


if __name__ == "__main__":
    main()
