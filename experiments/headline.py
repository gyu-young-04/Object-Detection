# -*- coding: utf-8 -*-
# 전체 합산 표(내 방 12장, 옷/책/가방): 시스템별로 맞는 박스, 틀린 박스, 정밀도, 책/옷/가방 영역을 덮은 비율을 한 표로 만든다.
#   채점은 recall_eval과 같은 영역 방식이다. 시스템:
#     DINO 기본(해상도 400, 점수 0.30) / DINO 조정(최선 이름과 점수) / DINO 조정 + 해상도 800 / OWLv2 단독(findmore의 점수 기준) / 기본 + 더 찾기
#   모델은 돌리지 않고 저장된 박스만 쓴다. 사진당 시간은 앞의 실험에서 잰 값(질의 수가 같은 것끼리 비교)을 적어 둔다.
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_eval as ev  # noqa: E402
from merge import iou, remove_containers, remove_duplicates  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load = lambda f: json.load(open(os.path.join(ROOT, "outputs", f), encoding="utf-8"))
D400, D800, OWL = load("detections_recall.json"), load("detections_dino800.json"), load("detections_owlv2.json")
ALL35 = "35" in sys.argv[1:]  # python headline.py 35 -> 내 방 35장 전체(표본 12장 + 나머지 23장, regions_rest.py의 영역)
OWL_L = {}  # OWLv2 large 결과(있을 때만 표에 넣는다)
if os.path.exists(os.path.join(ROOT, "outputs", "detections_owlv2_large.json")):
    OWL_L = load("detections_owlv2_large.json")
REST_ONLY = "rest" in sys.argv[1:]  # python headline.py rest -> 나머지 23장만. 이름과 점수 기준을 12장에서 골랐으므로 새 사진에서의 검증이다
if ALL35 or REST_ONLY:
    from regions_rest import REGIONS_REST
    for c in ev.REGIONS:
        ev.REGIONS[c].update(REGIONS_REST[c])
    D400.update(load("detections_recall_rest.json"))
    D800.update(load("detections_dino800_rest.json"))
    OWL.update(load("detections_owlv2_rest.json"))
    if OWL_L and os.path.exists(os.path.join(ROOT, "outputs", "detections_owlv2_large_rest.json")):
        OWL_L.update(load("detections_owlv2_large_rest.json"))
    if REST_ONLY:
        keep = set(load("detections_recall_rest.json"))
        D400, D800, OWL = ({p: v for p, v in d.items() if p in keep} for d in (D400, D800, OWL))
        OWL_L = {p: v for p, v in OWL_L.items() if p in keep}
if OWL_L and any(p not in OWL_L for p in D400):
    OWL_L = {}  # 일부 사진만 있으면 비교가 안 맞으므로 넣지 않는다
CATS = ["clothes", "book", "bag"]
G = ev.G


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boxes_of(src, photo, name, thr):
    pool = [{"category": "q", "score": b["score"], "box": b["box"]} for b in src[photo]["q"][name] if b["score"] >= thr]
    return remove_containers(remove_duplicates(sorted(pool, key=lambda d: -d["score"])), 0.8)


def system(kind, cat, photo):
    if kind == "DINO 기본 (400, 0.30)":
        return boxes_of(D400, photo, cat, 0.30)
    if kind == "DINO 조정 (400)":
        name, thr = {"clothes": ("jacket", 0.20), "book": ("books", 0.20), "bag": ("handbag", 0.30)}[cat]
        return boxes_of(D400, photo, name, thr)
    if kind == "DINO 조정 + 해상도 800":
        name, thr = {"clothes": ("jacket", 0.20), "book": ("books", 0.20), "bag": ("handbag", 0.30)}[cat]
        return boxes_of(D800, photo, name, thr)
    if kind == "OWLv2 단독":
        return boxes_of(OWL, photo, cat, {"clothes": 0.15, "book": 0.20, "bag": 0.25}[cat])
    if kind == "OWLv2 large 단독":
        return boxes_of(OWL_L, photo, cat, {"clothes": 0.15, "book": 0.20, "bag": 0.25}[cat])  # 점수 기준은 base에서 정한 값 그대로(large 전용으로 다시 고르지 않음)
    if kind == "기본 + 더 찾기":
        base = boxes_of(D400, photo, cat, 0.30)
        extra = [x for x in boxes_of(OWL, photo, cat, {"clothes": 0.15, "book": 0.20, "bag": 0.25}[cat]) if not any(iou(x["box"], b["box"]) > 0.5 for b in base)]
        return base + extra
    raise KeyError(kind)


KINDS = ["DINO 기본 (400, 0.30)", "DINO 조정 (400)", "DINO 조정 + 해상도 800", "OWLv2 단독"] + (["OWLv2 large 단독"] if OWL_L else []) + ["기본 + 더 찾기"]
TIME = {"DINO 기본 (400, 0.30)": "약 9초(질의 3개)", "DINO 조정 (400)": "약 9초(질의 3개)", "DINO 조정 + 해상도 800": "약 25초(질의 3개)", "OWLv2 단독": "약 8초(질의 6개 함께)", "OWLv2 large 단독": "측정값 참고", "기본 + 더 찾기": "약 17초"}
tot = {k: [0, 0, 0, 0] for k in KINDS}  # 맞음, 틀림, 덮은 넓이, 전체 넓이
print(f"내 방 {len(D400)}장, 영역 채점. 열: 카테고리별 맞음/틀림(덮은 비율)")
print(f"{'시스템':26}" + "".join(f"{c:>22}" for c in CATS) + f"{'합계 정밀도(95% 구간)':>26}{'합계 덮은 비율':>14}  시간")
for kind in KINDS:
    row = []
    for cat in CATS:
        r = w = num = den = 0
        for p in sorted(D400):
            W, H = D400[p]["size"]
            dw, dh, rects = ev.REGIONS[cat].get(p, (1, 1, []))
            gt = ev.to_mask([(x0 / dw * W, y0 / dh * H, x1 / dw * W, y1 / dh * H) for x0, y0, x1, y1 in rects], W, H)
            cov = np.zeros((G, G), bool)
            for b in system(kind, cat, p):
                bm = ev.to_mask([b["box"]], W, H)
                if (bm & gt).sum() / max(1, bm.sum()) >= 0.5:
                    r += 1
                    cov |= bm & gt
                else:
                    w += 1
            num += (cov & gt).sum()
            den += gt.sum()
        row.append(f"{r:3d}/{w:3d} ({num / den * 100:3.0f}%)")
        tot[kind][0] += r
        tot[kind][1] += w
        tot[kind][2] += num
        tot[kind][3] += den
    t = tot[kind]
    lo, hi = wilson(t[0], t[0] + t[1])
    print(f"{kind:26}" + "".join(f"{x:>22}" for x in row) + f"{t[0] / max(1, t[0] + t[1]) * 100:11.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f}){t[2] / t[3] * 100:13.0f}%  {TIME[kind]}")
