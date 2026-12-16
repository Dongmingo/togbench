"""TOGBench detector 3/3: DQ-DETR fine-tuned on AI-TOD-v2 (wo_xview).
Needs a dq-detr checkout (--repo, pinned in setup_detectors.sh) + its venv with the
compiled MultiScaleDeformableAttention op.
Runs on an image or a folder and writes detections to <out>/predictions.json;
with --save-img also writes annotated images.

  python dqdetr_infer.py --repo <dq-detr> --weights aitod_dqdetr_checkpoint.pth --source <images> --out <dir> --conf 0.001

8 classes: 0 airplane, 1 bridge, 2 storage-tank, 3 ship, 4 swimming-pool,
5 vehicle, 6 person, 7 wind-mill. Model was trained at imgsz=800 — keep it for tiny objects.

Model building + checkpoint loading reuse the repo's main_aitod.build_model_main; the
image is resized to short side 800 (max 1333) and ImageNet-normalised, as in training.
"""
import argparse, glob, json, os, sys

import torch
import torchvision.transforms.functional as TF
from PIL import Image

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--repo", required=True, help="dq-detr checkout")
REPO = os.path.abspath(_pre.parse_known_args()[0].repo)
sys.path.insert(0, REPO)

from util.slconfig import SLConfig
from util.misc import nested_tensor_from_tensor_list
from main_aitod import get_args_parser, build_model_main

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build(argv, output_dir):
    """Parse the repo's own argument set and merge the SLConfig (as main_aitod does)."""
    args = argparse.ArgumentParser(parents=[get_args_parser()], add_help=False).parse_args(argv)
    args.distributed = False; args.rank = 0; args.world_size = 1
    args.gpu = 0; args.local_rank = 0; args.amp = False
    args.output_dir = output_dir
    os.makedirs(args.output_dir, exist_ok=True)
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    for k, v in cfg._cfg_dict.to_dict().items():
        if k not in vars(args):
            setattr(args, k, v)
    if not getattr(args, "use_ema", None):
        args.use_ema = False
    if not getattr(args, "debug", None):
        args.debug = False
    return args


def preprocess(pil, size=800, max_size=1333):
    w, h = pil.size
    scale = size / min(w, h)
    if max(w, h) * scale > max_size:
        scale = max_size / max(w, h)
    img = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))))
    return TF.normalize(TF.to_tensor(img), MEAN, STD)

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
CLASSES = ["airplane", "bridge", "storage-tank", "ship",
           "swimming-pool", "vehicle", "person", "wind-mill"]

# Options the working infer recipe passes to reconstruct the model exactly.
DEFAULT_OPTIONS = ["dn_scalar=100", "embed_init_tgt=False", "dn_label_coef=1.0",
                   "dn_bbox_coef=1.0", "use_ema=False", "dn_box_noise_scale=1.0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="dq-detr checkout")
    ap.add_argument("--weights", required=True, help="aitod_dqdetr_checkpoint.pth")
    ap.add_argument("--config", default=os.path.join(REPO, "config", "DQ_5scale.py"))
    ap.add_argument("--source", required=True, help="image file or a directory of images")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--conf", type=float, default=0.30,
                    help="score threshold (raw eval used 0.001; 0.30 is a sane display default)")
    ap.add_argument("--device", default="0", help="'0' for GPU 0, 'cuda:0', or 'cpu'")
    ap.add_argument("--save-img", action="store_true", help="also save annotated images")
    cli = ap.parse_args()
    cli.device = "cpu" if cli.device == "cpu" else (f"cuda:{cli.device}" if cli.device.isdigit() else cli.device)

    if os.path.isdir(cli.source):
        files = sorted(f for f in glob.glob(os.path.join(cli.source, "*")) if f.lower().endswith(EXTS))
    else:
        files = [cli.source]
    if not files:
        raise SystemExit(f"no images found in {cli.source}")
    os.makedirs(cli.out, exist_ok=True)

    argv = ["-c", cli.config, "--resume", cli.weights, "--device", cli.device,
            "--options", *DEFAULT_OPTIONS]
    args = build(argv, os.path.join(os.path.abspath(cli.out), "_dqdetr_logs"))

    device = torch.device(args.device)
    model, _, postprocessors = build_model_main(args)
    model.to(device)
    model.load_state_dict(torch.load(args.resume, map_location="cpu")["model"])
    model.eval()

    preds = []
    with torch.no_grad():
        for path in files:
            pil = Image.open(path).convert("RGB")
            W, H = pil.size
            samples = nested_tensor_from_tensor_list([preprocess(pil).to(device)])
            outputs = model(samples)
            orig = torch.tensor([[H, W]]).to(device)
            r = postprocessors["bbox"](outputs, orig, outputs["num_select"])[0]
            sc = r["scores"].cpu().numpy(); bx = r["boxes"].cpu().numpy(); lb = r["labels"].cpu().numpy()
            keep = []
            for b, s, l in zip(bx, sc, lb):
                if s < cli.conf:
                    continue
                x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                preds.append({"image": os.path.basename(path), "category_id": int(l),
                              "category_name": CLASSES[int(l)],
                              "bbox": [round(x1, 2), round(y1, 2),
                                       round(x2 - x1, 2), round(y2 - y1, 2)],  # xywh
                              "score": round(float(s), 4)})
                keep.append((x1, y1, x2, y2, int(l), float(s)))
            if cli.save_img:
                _save_annotated(pil, keep, os.path.join(cli.out, "annotated", os.path.basename(path)))

    outjson = os.path.join(cli.out, "predictions.json")
    json.dump(preds, open(outjson, "w"), indent=1)
    print(f"{len(preds)} detections over {len(files)} images -> {outjson}"
          + (f"  (annotated: {cli.out}/annotated/)" if cli.save_img else ""))


def _save_annotated(pil, dets, out_path):
    from PIL import ImageDraw
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    im = pil.copy()
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2, l, s in dets:
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0))
        d.text((x1, max(0, y1 - 10)), f"{CLASSES[l]} {s:.2f}", fill=(255, 0, 0))
    im.save(out_path)


if __name__ == "__main__":
    main()
