#!/usr/bin/env python3
"""TOGBench Detectability (Det4) score (paper Sec. 4.2, Eqs. 3-10).

Four detection-derived axes, evaluated with a fixed detector ensemble against GT:
  presence      (recall: fraction of GT objects detected)
  localization  (mean IoU of found objects)
  class         (correct class if found)
  size          (fraction of matched objects off by >30% in linear size)
Each axis is turned into a real-anchored severity, combined per class by a non-compensatory
power-mean (p=2) over the 4 axes, then macro-combined across classes (p=2) into a single
0-100 Detectability score (100 = as detectable as real).

Inputs: detector predictions for the GENERATED 500 and for the REAL 500 (the real anchor), one
predictions.json per detector: a list of {"image": <file_name>, "category_id": int, "bbox":[x,y,w,h],
"score": float}. Run the detector ensemble (yolo26x, dome, dqdetr) on both image sets first.
"""
import os, json, argparse
import numpy as np

CLASSES = ["airplane","bridge","storage-tank","ship","swimming-pool","vehicle","person"]
DETECTORS = ["yolo26x", "dome", "dqdetr"]
CONF = 0.3; K_DIST = 1.0; CLIP = 1.5; P = 2; MIN_N = 50
BIG, SMALL = 1.3, 1.0 / 1.3
W_AXIS = {"presence": 1.0, "localization": 1.0, "class": 1.0, "size": 1.0}
AXES = ["presence", "localization", "class", "size"]
QUAL = {"localization", "class", "size"}   # gated below MIN_N matched detections


def area(b): return max(b[2], 0) * max(b[3], 0)
def iou(a, b):
    ax2, ay2, bx2, by2 = a[0]+a[2], a[1]+a[3], b[0]+b[2], b[1]+b[3]
    ix, iy = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(ix2-ix, 0) * max(iy2-iy, 0); u = area(a)+area(b)-inter
    return inter/u if u > 0 else 0.0


def load_pred(path):
    if not os.path.exists(path): return None
    by = {}
    for r in json.load(open(path)):
        if r["score"] >= CONF:
            by.setdefault(r["image"], []).append((r["category_id"], r["bbox"]))
    return by


def match_axes(gt, preds):
    """Greedy center-in-box match; return pooled per-class lists: matched-flags(presence),
    found-IoU(loc), correct(class), size-ratio(size)."""
    found = {c: [] for c in range(7)}; ious = {c: [] for c in range(7)}
    correct = {c: [] for c in range(7)}; ratios = {c: [] for c in range(7)}
    for img, gboxes in gt.items():
        pl = preds.get(img, [])
        gcen = [(gb[0]+gb[2]/2, gb[1]+gb[3]/2, area(gb)**0.5) for (_, gb) in gboxes]
        cand = []
        for pi, (pc, pb) in enumerate(pl):
            pcx, pcy = pb[0]+pb[2]/2, pb[1]+pb[3]/2
            for gi, (gcx, gcy, r) in enumerate(gcen):
                d = ((pcx-gcx)**2 + (pcy-gcy)**2) ** 0.5
                if d <= K_DIST * r: cand.append((d, pi, gi))
        cand.sort(); used = set(); belong = {i: [] for i in range(len(gboxes))}
        for d, pi, gi in cand:
            if pi in used: continue
            used.add(pi); belong[gi].append(pi)
        for gi, (gc, gb) in enumerate(gboxes):
            pis = belong[gi]
            found[gc].append(1.0 if pis else 0.0)
            if not pis: continue
            best = max(pis, key=lambda pi: iou(pl[pi][1], gb))
            ious[gc].append(iou(pl[best][1], gb))
            for pi in pis: correct[gc].append(1.0 if pl[pi][0] == gc else 0.0)
            ratios[gc].append((area(pl[best][1]) / max(area(gb), 1e-9)) ** 0.5)
    return found, ious, correct, ratios


def eval_set(gt, preds_root):
    A = {c: {"found": [], "iou": [], "correct": [], "ratio": []} for c in range(7)}
    used_det = 0
    for det in DETECTORS:
        pr = load_pred(os.path.join(preds_root, det, "predictions.json"))
        if pr is None: continue
        used_det += 1
        f, i, cc, rr = match_axes(gt, pr)
        for c in range(7):
            A[c]["found"] += f[c]; A[c]["iou"] += i[c]; A[c]["correct"] += cc[c]; A[c]["ratio"] += rr[c]
    if used_det == 0: raise SystemExit(f"no detector predictions found under {preds_root}")
    out = {}
    for c in range(7):
        rat = np.array(A[c]["ratio"])
        out[CLASSES[c]] = {
            "presence": float(np.mean(A[c]["found"])) if A[c]["found"] else None,
            "localization": float(np.mean(A[c]["iou"])) if A[c]["iou"] else None,
            "class": float(np.mean(A[c]["correct"])) if A[c]["correct"] else None,
            "size": float(np.mean((rat > BIG) | (rat < SMALL))) if len(rat) else None,
            "n_matched": int(len(rat)),
        }
    return out


def s_higher_better(R, G):        # presence / loc / class : real is ceiling
    if R is None or G is None or R <= 0: return None
    return float(np.clip((R - G) / R, 0, CLIP))
def s_lower_rate(R, G):           # size : defect fraction, real is floor
    if R is None or G is None or (1 - R) <= 0: return None
    return float(np.clip((G - R) / (1 - R), 0, CLIP))
def powmean(vals, wts, p):
    v = np.asarray(vals, float); w = np.asarray(wts, float)
    return float((np.sum(w * v ** p) / np.sum(w)) ** (1.0 / p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="benchmark_500.json (COCO)")
    ap.add_argument("--gen-preds", required=True, help="root dir with <detector>/predictions.json for the GENERATED 500")
    ap.add_argument("--real-preds", required=True, help="root dir with <detector>/predictions.json for the REAL 500 (anchor)")
    ap.add_argument("--out", default="detectability_scores.json")
    A = ap.parse_args()
    j = json.load(open(A.gt)); fn = {im["id"]: im["file_name"] for im in j["images"]}
    gt = {}
    for a in j["annotations"]:
        gt.setdefault(fn[a["image_id"]], []).append((a["category_id"], a["bbox"]))
    R = eval_set(gt, A.real_preds); G = eval_set(gt, A.gen_preds)

    MAP = {"presence": s_higher_better, "localization": s_higher_better, "class": s_higher_better, "size": s_lower_rate}
    per = {}
    for c in CLASSES:
        sev = {}
        for ax in AXES:
            s = MAP[ax](R[c][ax], G[c][ax])
            if s is None: continue
            if ax in QUAL and G[c]["n_matched"] < MIN_N: continue    # gate low-N quality axes
            sev[ax] = s
        if not sev:
            per[c] = {"detectability": None, "n_matched": G[c]["n_matched"], "axes": {}}
            continue
        q = powmean([sev[a] for a in sev], [W_AXIS[a] for a in sev], P)
        per[c] = {"detectability": round(100*(1-q), 2), "n_matched": G[c]["n_matched"],
                  "axes": {a: round(sev[a], 3) for a in sev},
                  "worst_axis": max(sev, key=sev.get)}
    scored = [c for c in CLASSES if per[c]["detectability"] is not None]
    macro_q = powmean([1 - per[c]["detectability"]/100 for c in scored], [1]*len(scored), P)
    out = {"metric": "Detectability (Det-4): p=2 over {presence,localization,class,size}, macro p=2, 0-100 (higher=better)",
           "detectors": DETECTORS, "detectability_score": round(100*(1-macro_q), 2), "per_class": per}
    json.dump(out, open(A.out, "w"), indent=1)
    print(json.dumps({"detectability_score": out["detectability_score"],
                      "per_class": {c: per[c]["detectability"] for c in CLASSES}}, indent=1))


if __name__ == "__main__":
    main()
