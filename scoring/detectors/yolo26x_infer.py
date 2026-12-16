"""TOGBench detector 1/3: YOLO26x fine-tuned on AI-TOD-v2 (wo_xview).
Only needs `ultralytics` (see setup_detectors.sh). Runs on an image or a folder and writes
detections to <out>/predictions.json; with --save-img also writes annotated images.

  python yolo26x_infer.py --weights aitod_yolo26x_best.pt --source <images> --out <dir> --conf 0.001

8 classes: airplane, bridge, storage-tank, ship, swimming-pool, vehicle, person, wind-mill
(names are embedded in the weights). Model was trained at imgsz=800 — keep it for tiny objects.
"""
import argparse, glob, json, os
from ultralytics import YOLO

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="aitod_yolo26x_best.pt")
    ap.add_argument("--source", required=True, help="image file or a directory of images")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--imgsz", type=int, default=800, help="keep 800 (training size; matters for tiny objects)")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="confidence threshold (F1-optimal on AI-TOD test = 0.344)")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU")
    ap.add_argument("--device", default="0", help="'0' for GPU 0, or 'cpu'")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-img", action="store_true", help="also save annotated images")
    args = ap.parse_args()

    if os.path.isdir(args.source):
        files = sorted(f for f in glob.glob(os.path.join(args.source, "*")) if f.lower().endswith(EXTS))
    else:
        files = [args.source]
    if not files:
        raise SystemExit(f"no images found in {args.source}")
    os.makedirs(args.out, exist_ok=True)

    model = YOLO(args.weights)
    preds = []
    for i in range(0, len(files), args.batch):
        chunk = files[i:i + args.batch]
        results = model.predict(source=chunk, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                max_det=1000, device=args.device, verbose=False,
                                save=args.save_img, project=args.out, name="annotated", exist_ok=True)
        for path, r in zip(chunk, results):
            b = r.boxes
            if b is None:
                continue
            xyxy = b.xyxy.cpu().numpy(); cls = b.cls.cpu().numpy().astype(int); conf = b.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, s in zip(xyxy, cls, conf):
                preds.append({"image": os.path.basename(path), "category_id": int(c),
                              "category_name": model.names[int(c)],
                              "bbox": [round(float(x1), 2), round(float(y1), 2),
                                       round(float(x2 - x1), 2), round(float(y2 - y1), 2)],  # xywh
                              "score": round(float(s), 4)})
    outjson = os.path.join(args.out, "predictions.json")
    json.dump(preds, open(outjson, "w"), indent=1)
    print(f"{len(preds)} detections over {len(files)} images -> {outjson}"
          + (f"  (annotated: {args.out}/annotated/)" if args.save_img else ""))


if __name__ == "__main__":
    main()
