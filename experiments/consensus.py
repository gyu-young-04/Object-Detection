# -*- coding: utf-8 -*-
# 두 모델 합의 신호: Grounding DINO(기본, 점수 0.30)와 OWLv2가 "같은 위치(같은 카테고리, 겹침 0.5 초과)"에서 둘 다 박스를 냈는지가 정밀도의 단서가 되는지 본다.
#   박스를 세 묶음으로 나눈다: 둘 다 찾음 / DINO만 / OWLv2만. 묶음별 정밀도를 웹 40장(저장된 채점)과 내 방 12장(영역 채점)에서 구한다.
#   모델은 돌리지 않는다. 저장된 박스와 기존 채점만 쓴다. (카테고리 안에서 중복 제거, 큰 박스 제거까지만 적용하고 카테고리 간 충돌 규칙은 쓰지 않는다)
# 사용: python experiments\consensus.py
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_eval as ev  # noqa: E402  (영역 채점, 내 방 12장)
from merge import iou, remove_containers, remove_duplicates  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
SAME = 0.5


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boxes_of(model_json, photo, name, thr):
    pool = [{"category": "q", "score": b["score"], "box": b["box"]} for b in model_json[photo]["q"][name] if b["score"] >= thr]
    return remove_containers(remove_duplicates(sorted(pool, key=lambda d: -d["score"])), 0.8)


def groups(dino, owl, photo, dname, dthr, oname, othr):
    # 같은 위치끼리 짝지어 {둘 다, DINO만, OWLv2만} 박스 목록을 만든다 (둘 다는 DINO 박스를 대표로 쓴다)
    d = boxes_of(dino, photo, dname, dthr)
    o = boxes_of(owl, photo, oname, othr)
    both = [x for x in d if any(iou(x["box"], y["box"]) > SAME for y in o)]
    d_only = [x for x in d if x not in both]
    o_only = [y for y in o if not any(iou(x["box"], y["box"]) > SAME for x in d)]
    return both, d_only, o_only


# ---------- 웹 40장 (저장된 채점) ----------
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
for fn, key in [("precision_labels_variants.json", "labels"), ("precision_labels_web_recall.json", "labels"), ("precision_labels_web_owl.json", "labels"), ("precision_labels_web_owl2.json", "labels")]:
    pool += [{"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]} for x in json.load(open(os.path.join(E, fn), encoding="utf-8"))[key]]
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


dino_web = json.load(open(os.path.join(ROOT, "outputs", "detections_web_recall.json"), encoding="utf-8"))
owl_web = json.load(open(os.path.join(ROOT, "outputs", "detections_owlv2_web.json"), encoding="utf-8"))
photos = sorted(set(dino_web) & set(owl_web))
WEB = {"clothes": ("clothes", 0.30, "clothes", 0.15), "book": ("book", 0.30, "book", 0.30), "bag": ("bag", 0.30, "bag", 0.30)}  # (DINO 이름, 점수, OWL 이름, 점수): 채점된 구간 안에서 고름
print(f"[웹 {len(photos)}장] 정밀도(맞음/채점된 박스, 95% 구간). 맞음=엄격(애매는 틀림). 채점 안 된 박스는 제외")
for cat, (dn, dt, on, ot) in WEB.items():
    tot = {"둘 다": [], "DINO만": [], "OWLv2만": []}
    for ph in photos:
        b, d, o = groups(dino_web, owl_web, ph, dn, dt, on, ot)
        # 둘 다 / DINO만은 DINO 박스, OWLv2만은 OWLv2 박스의 위치로 채점을 찾는다
        for key, lst in (("둘 다", b), ("DINO만", d), ("OWLv2만", o)):
            tot[key] += [label_of(ph, cat, x["box"]) for x in lst]
    print(f"  {cat} (DINO {dn}@{dt}, OWL {on}@{ot})")
    for key, vs in tot.items():
        lab = [v for v in vs if v is not None]
        k = sum(1 for v in lab if v == "OP")
        lo, hi = wilson(k, len(lab))
        print(f"    {key:7} 박스 {len(vs):3} (채점됨 {len(lab):3})  정밀도 {k / max(1, len(lab)) * 100:5.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f})")

# ---------- 내 방 12장 (영역 채점) ----------
dino_room = json.load(open(os.path.join(ROOT, "outputs", "detections_recall.json"), encoding="utf-8"))
owl_room = json.load(open(os.path.join(ROOT, "outputs", "detections_owlv2.json"), encoding="utf-8"))
if "35" in sys.argv[1:]:  # python consensus.py 35 -> 내 방 35장(표본 12장 + 나머지 23장)
    from regions_rest import REGIONS_REST
    for c in ev.REGIONS:
        ev.REGIONS[c].update(REGIONS_REST[c])
    dino_room.update(json.load(open(os.path.join(ROOT, "outputs", "detections_recall_rest.json"), encoding="utf-8")))
    owl_room.update(json.load(open(os.path.join(ROOT, "outputs", "detections_owlv2_rest.json"), encoding="utf-8")))
ROOM ={"clothes": ("clothes", 0.30, "clothes", 0.15), "book": ("book", 0.30, "book", 0.20), "bag": ("bag", 0.30, "bag", 0.25)}
print(f"\n[내 방 {len(dino_room)}장] 정밀도(영역 채점: 박스 넓이의 50% 이상이 그 물건 영역 안이면 맞음)")
for cat, (dn, dt, on, ot) in ROOM.items():
    res_ = {"둘 다": [0, 0], "DINO만": [0, 0], "OWLv2만": [0, 0]}
    for ph in dino_room:
        W, H = dino_room[ph]["size"]
        dw, dh, rects = ev.REGIONS[cat].get(ph, (1, 1, []))
        gt = ev.to_mask([(x0 / dw * W, y0 / dh * H, x1 / dw * W, y1 / dh * H) for x0, y0, x1, y1 in rects], W, H)
        b, d, o = groups(dino_room, owl_room, ph, dn, dt, on, ot)
        for key, lst in (("둘 다", b), ("DINO만", d), ("OWLv2만", o)):
            for x in lst:
                bm = ev.to_mask([x["box"]], W, H)
                ok = (bm & gt).sum() / max(1, bm.sum()) >= 0.5
                res_[key][0 if ok else 1] += 1
    print(f"  {cat} (DINO {dn}@{dt}, OWL {on}@{ot})")
    for key, (r, w) in res_.items():
        lo, hi = wilson(r, r + w)
        print(f"    {key:7} 박스 {r + w:3}  정밀도 {r / max(1, r + w) * 100:5.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f})")
