#!/usr/bin/env python3
"""Render the TOG-Bench generation-condition masks from benchmark_500.json.

The baseline generator (OminiControl spatial-LoRA on FLUX) is conditioned on a
class-colored bounding-box mask: an 800x800 image, black background, one filled
rectangle per GT object, colored by class, drawn largest-area-first so smaller
boxes stay on top of larger ones. This reproduces that canonical condition so you
can feed the exact same layout to your own generator (or adapt it to your
conditioning). The palette and convention were verified against the canonical
`bbox_mask_class` masks the baseline was trained and inferred with.

Output: one PNG per benchmark image, named by its `file_name`.
Requires: Pillow.
"""
import os, json, argparse
from PIL import Image, ImageDraw

# category id -> RGB. Canonical bbox_mask_class palette. (id 7 wind-mill was dropped in v1.0.)
CAT2COLOR = {
    0: (255, 0, 0),      # airplane
    1: (255, 165, 0),    # bridge
    2: (255, 255, 0),    # storage-tank
    3: (0, 255, 0),      # ship
    4: (0, 255, 255),    # swimming-pool
    5: (0, 0, 255),      # vehicle
    6: (255, 0, 255),    # person
}
SIZE = 800               # canvas side (px); GT boxes are given in each image's native size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, help="benchmark_500.json (COCO)")
    ap.add_argument("--out", required=True, help="output dir; writes one <file_name> mask PNG per image")
    ap.add_argument("--size", type=int, default=SIZE)
    a = ap.parse_args()

    j = json.load(open(a.benchmark))
    imgs = {im["id"]: im for im in j["images"]}
    anns = {}
    for an in j["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    os.makedirs(a.out, exist_ok=True)

    n_img = n_box = 0
    for iid, im in imgs.items():
        sc = a.size / float(im.get("width", a.size))          # native GT coords -> canvas px
        canvas = Image.new("RGB", (a.size, a.size), (0, 0, 0))
        dr = ImageDraw.Draw(canvas)
        # largest area first: smaller boxes are drawn last and stay visible on top
        for an in sorted(anns.get(iid, []), key=lambda z: z["bbox"][2] * z["bbox"][3], reverse=True):
            x, y, w, h = [v * sc for v in an["bbox"]]
            dr.rectangle([x, y, x + w, y + h], fill=CAT2COLOR[an["category_id"]])
            n_box += 1
        canvas.save(os.path.join(a.out, im["file_name"]))
        n_img += 1
    print(f"[render_condition_masks] wrote {n_img} masks, {n_box} boxes -> {a.out}")


if __name__ == "__main__":
    main()
