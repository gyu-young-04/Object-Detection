# -*- coding: utf-8 -*-
# 점수 보정(신뢰도 표): 점수가 높은 박스일수록 정말 더 정확한가? 점수 구간별 정밀도를 모델별로 구한다(앱에서 "확신도"를 보여줄 수 있는지 보려는 것).
#   웹 40장: 저장된 채점과 짝이 있는 박스만 센다(채점 안 된 박스는 제외, 점수가 낮은 구간은 표본이 채점된 곳에 치우칠 수 있다).
#   내 방 12장: 영역 채점(옷/책/가방). 모델: Grounding DINO(점수 0.30 이상 기본, 0.15~0.30은 낮춘 지점)와 OWLv2.
# 사용: python experiments\calibration.py
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_eval as ev  # noqa: E402
from merge import iou, remove_containers, remove_duplicates  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "docs", "eval")
load = lambda f: json.load(open(os.path.join(ROOT, "outputs", f), encoding="utf-8"))
CONTROL = {"web7.webp", "web8.webp"}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# 웹 채점 풀
pool = []
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        if name in CONTROL:
            continue
        for i, d in enumerate(r["detections"], 1):
            pool.append({"photo": name, "category": d["category"], "box": d["box"], "v": "OP" if lab[name][str(i)]["v"] in "OP" else lab[name][str(i)]["v"]})
for fn in ("precision_labels_variants.json", "precision_labels_web_recall.json", "precision_labels_web_owl.json", "precision_labels_web_owl2.json"):
    pool += [{"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]} for x in json.load(open(os.path.join(E, fn), encoding="utf-8"))["labels"]]
for x in json.load(open(os.path.join(E, "precision_labels_base_new71.json"), encoding="utf-8"))["boxes"]:
    pool.append({"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]})
for x in json.load(open(os.path.join(E, "precision_labels_t020.json"), encoding="utf-8"))["boxes"]:
    pool.append({"photo": x["photo"], "category": x["category"], "box": x["box"], "v": "OP" if x["v"] in "OP" else x["v"]})
for ph, rows in json.load(open(os.path.join(E, "precision_labels_garment_new24.json"), encoding="utf-8"))["labels"].items():
    for x in rows.values():
        pool.append({"photo": ph, "category": "clothes", "box": x["box"], "v": "OP" if x["v"] in "OP" else x["v"]})
by_photo = {}
for p in pool:
    by_photo.setdefault(p["photo"], []).append(p)


def label_of(photo, cat, box):
    best = None
    for p in by_photo.get(photo, []):
        if p["category"] == cat and iou(p["box"], box) > 0.5:
            if best is None or iou(p["box"], box) > best[0]:
                best = (iou(p["box"], box), p["v"])
    return best[1] if best else None


def table(title, items, bins):
    # items: [(score, 맞음 여부)]
    print(f"\n{title}")
    for lo_, hi_ in bins:
        sel = [ok for s, ok in items if lo_ <= s < hi_]
        k = sum(sel)
        lo, hi = wilson(k, len(sel))
        print(f"  점수 {lo_:.2f}~{hi_:.2f}: 박스 {len(sel):3}  정밀도 {k / max(1, len(sel)) * 100:5.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f})")


# ---------- 웹 40장: OWLv2 (점수 0.05 이상 전체에서 채점된 박스) ----------
owl_web = load("detections_owlv2_web.json")
items = []
for ph, r in owl_web.items():
    for cat in ["clothes", "book", "bag", "bottle", "shoes", "box"]:
        pool_ = [{"category": "q", "score": b["score"], "box": b["box"]} for b in r["q"][cat]]
        for b in remove_containers(remove_duplicates(sorted(pool_, key=lambda d: -d["score"])), 0.8):
            v = label_of(ph, cat, b["box"])
            if v is not None:
                items.append((b["score"], v == "OP"))
table("[웹 40장] OWLv2 (6개 카테고리 합침, 채점된 박스만)", items, [(0.05, 0.15), (0.15, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 1.01)])

# ---------- 웹 40장: Grounding DINO (0.20 이상) ----------
dino_web = load("detections_web_recall.json")
items = []
for ph, r in dino_web.items():
    for cat in ["clothes", "book", "bag"]:
        pool_ = [{"category": "q", "score": b["score"], "box": b["box"]} for b in r["q"][cat]]
        for b in remove_containers(remove_duplicates(sorted(pool_, key=lambda d: -d["score"])), 0.8):
            v = label_of(ph, cat, b["box"])
            if v is not None:
                items.append((b["score"], v == "OP"))
table("[웹 40장] Grounding DINO (옷/책/가방 합침, 채점된 박스만)", items, [(0.20, 0.25), (0.25, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 1.01)])

# ---------- 내 방: 영역 채점 (기본 12장, 인자 35면 35장) ----------
ROOMS35 = "35" in sys.argv[1:]
if ROOMS35:
    from regions_rest import REGIONS_REST
    for c in ev.REGIONS:
        ev.REGIONS[c].update(REGIONS_REST[c])
NR = 35 if ROOMS35 else 12
for title, fn, rest_fn, bins in ((f"[내 방 {NR}장] OWLv2 (옷/책/가방 합침, 영역 채점)", "detections_owlv2.json", "detections_owlv2_rest.json", [(0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.30), (0.30, 1.01)]),
                                 (f"[내 방 {NR}장] Grounding DINO 400 (옷/책/가방 합침, 영역 채점)", "detections_recall.json", "detections_recall_rest.json", [(0.15, 0.20), (0.20, 0.25), (0.25, 0.30), (0.30, 0.40), (0.40, 1.01)])):
    data = load(fn)
    if ROOMS35:
        data.update(load(rest_fn))
    items = []
    for ph, r in data.items():
        W, H = r["size"]
        for cat in ["clothes", "book", "bag"]:
            dw, dh, rects = ev.REGIONS[cat].get(ph, (1, 1, []))
            gt = ev.to_mask([(x0 / dw * W, y0 / dh * H, x1 / dw * W, y1 / dh * H) for x0, y0, x1, y1 in rects], W, H)
            pool_ = [{"category": "q", "score": b["score"], "box": b["box"]} for b in r["q"][cat]]
            for b in remove_containers(remove_duplicates(sorted(pool_, key=lambda d: -d["score"])), 0.8):
                bm = ev.to_mask([b["box"]], W, H)
                items.append((b["score"], (bm & gt).sum() / max(1, bm.sum()) >= 0.5))
    table(title, items, bins)
