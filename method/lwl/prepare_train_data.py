#!/usr/bin/env python3
"""Build the training inputs for method/lwl from AI-TOD-v2 (wo_xview) train.

Writes, under --out:
  bbox_mask_class/train/<stem>.png   class-coloured box masks (800x800)
  captions/train/<stem>.json         {"prompt": ...} from captions_train.jsonl (Qwen3-VL-32B-Instruct)
  images -> --images                 symlink to your AI-TOD image directory
  aitodv2_wo_xview_train.json        copy of --ann (boxes for the Layout-Weighted Loss)

Training masks use the rasterisation the released checkpoints were trained with:
annotations in json order, integer-rounded corners, wind-mill (id 7) in white.
(The benchmark masks from benchmark/render_condition_masks.py draw largest box first
without rounding; both are what the paper's runs used.)
"""
import argparse, json, os, shutil
from collections import defaultdict
from PIL import Image, ImageDraw

PALETTE = {0: (255, 0, 0), 1: (255, 165, 0), 2: (255, 255, 0), 3: (0, 255, 0),
           4: (0, 255, 255), 5: (0, 0, 255), 6: (255, 0, 255), 7: (255, 255, 255)}
SIZE = 800


def render(anns):
    im = Image.new("RGB", (SIZE, SIZE), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for a in anns:
        x, y, w, h = a["bbox"]
        d.rectangle([round(x), round(y), round(x + w), round(y + h)], fill=PALETTE[a["category_id"]])
    return im


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="aitodv2_wo_xview_train.json (AI-TOD-v2, xView removed)")
    ap.add_argument("--images", required=True, help="dir with the AI-TOD train images (<file_name>.png, 800 px)")
    ap.add_argument("--captions", default=os.path.join(here, "captions_train.jsonl"))
    ap.add_argument("--out", required=True, help="e.g. <OminiControl checkout>/data")
    a = ap.parse_args()

    j = json.load(open(a.ann))
    anns = defaultdict(list)
    for an in j["annotations"]:
        anns[an["image_id"]].append(an)
    md, cd = os.path.join(a.out, "bbox_mask_class", "train"), os.path.join(a.out, "captions", "train")
    os.makedirs(md, exist_ok=True); os.makedirs(cd, exist_ok=True)
    for im in j["images"]:
        assert im["width"] == SIZE, im   # a few images are 788 or 801 tall; the mask is always 800x800
        render(anns[im["id"]]).save(os.path.join(md, im["file_name"]))
    caps = [json.loads(l) for l in open(a.captions)]
    for c in caps:
        json.dump({"prompt": c["prompt"]}, open(os.path.join(cd, c["file_name"][:-4] + ".json"), "w"))
    link = os.path.join(a.out, "images")
    if not os.path.exists(link):
        os.symlink(os.path.abspath(a.images), link)
    shutil.copy(a.ann, os.path.join(a.out, "aitodv2_wo_xview_train.json"))
    print(f"{len(j['images'])} masks, {len(caps)} captions -> {a.out}")


if __name__ == "__main__":
    main()
