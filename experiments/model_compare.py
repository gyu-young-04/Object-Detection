# -*- coding: utf-8 -*-
# 모델 비교와 트레이드오프(내 방 35장, 옷/책/가방, 영역 채점): 모델 x 질의 이름 x 점수 기준을 바꿔 가며 정밀도와 덮은 비율이 어떻게 달라지는지 본다.
#   모델: Grounding DINO tiny(해상도 400, 800), OWLv2 base, OWLv2 large, MM-Grounding-DINO tiny, OmDet-Turbo tiny (저장된 박스가 있는 것만)
#   이름: "기본"(clothes/book/bag) 또는 "조정"(jacket/books/handbag)
#   (1) 곡선: 점수 기준을 바꿀 때 (정밀도, 덮은 비율)이 어떻게 움직이는가 = 트레이드오프
#   (2) 자동 선택: 점수 기준을 12장(표본 A)에서만 정하고(정밀도와 덮은 비율의 조화평균 F가 최대인 값), 나머지 23장(B)에서 검증한다. 모델마다 같은 규칙이라 공정하다.
#   채점은 recall_eval과 같은 영역 방식. 모델은 돌리지 않는다.
# 사용: python experiments\model_compare.py        -> 표를 출력하고 outputs\compare_data.json(웹 비교 화면 /compare 용)도 저장
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_eval as ev  # noqa: E402
from merge import remove_containers, remove_duplicates  # noqa: E402
from regions_rest import REGIONS_REST  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = lambda f: os.path.join(ROOT, "outputs", f)
for _c in ev.REGIONS:
    ev.REGIONS[_c].update(REGIONS_REST[_c])
CATS = ["clothes", "book", "bag"]
G = ev.G
SYSTEMS = {  # 이름: 결과 파일들(합쳐서 쓴다)
    "DINO 400": ["detections_recall.json", "detections_recall_rest.json"],
    "DINO 800": ["detections_dino800.json", "detections_dino800_rest.json"],
    "OWLv2 base": ["detections_owlv2.json", "detections_owlv2_rest.json"],
    "OWLv2 large": ["detections_owlv2_large.json", "detections_owlv2_large_rest.json"],
    # MM-Grounding-DINO는 이 환경에서 박스가 깨져(폭 0) 비교에서 뺐다. 저장 파일(detections_mmgdino_rooms35.json)은 증거로 남겨 둔다. run_other_models.py 참고
    "OmDet-Turbo": ["detections_omdet_rooms35.json"],
}
NAMESETS = {"기본 이름": {"clothes": "clothes", "book": "book", "bag": "bag"}, "조정 이름": {"clothes": "jacket", "book": "books", "bag": "handbag"}}
THRS = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
data = {}
for s, files in SYSTEMS.items():
    d = {}
    for f in files:
        if os.path.exists(OUT(f)):
            d.update(json.load(open(OUT(f), encoding="utf-8")))
    if d:
        data[s] = d
ALL = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
A = ALL[::3]  # 정하는 표본 12장
B = [p for p in ALL if p not in A]  # 검증 23장
data = {s: d for s, d in data.items() if all(p in d for p in ALL)}  # 35장이 다 있는 모델만
GT = {}
for p in ALL:
    W, H = next(iter(data.values()))[p]["size"] if data else (1, 1)
    for c in CATS:
        dw, dh, rects = ev.REGIONS[c].get(p, (1, 1, []))
        GT[(p, c)] = ev.to_mask([(x0 / dw * W, y0 / dh * H, x1 / dw * W, y1 / dh * H) for x0, y0, x1, y1 in rects], W, H)
_cache = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boxes_of(s, p, name, thr):
    # 넓이가 0인 박스(MM-Grounding-DINO가 낮은 점수에서 가끔 냄)는 박스가 아니므로 버린다
    pool = [{"category": "q", "score": b["score"], "box": b["box"]} for b in data[s][p]["q"][name]
            if b["score"] >= thr and b["box"][2] > b["box"][0] and b["box"][3] > b["box"][1]]
    return remove_containers(remove_duplicates(sorted(pool, key=lambda d: -d["score"])), 0.8)


def score(s, ns, cat, thr, photos):
    # 사진 목록에서 (맞는 박스, 틀린 박스, 덮은 넓이, 정답 넓이)를 센다
    name = NAMESETS[ns][cat]
    r = w = num = den = 0
    for p in photos:
        key = (s, name, thr, p, cat)
        if key not in _cache:
            W, H = data[s][p]["size"]
            gt = GT[(p, cat)]
            cov = np.zeros((G, G), bool)
            rr = ww = 0
            for b in boxes_of(s, p, name, thr):
                bm = ev.to_mask([b["box"]], W, H)
                if (bm & gt).sum() / max(1, bm.sum()) >= 0.5:
                    rr += 1
                    cov |= bm & gt
                else:
                    ww += 1
            _cache[key] = (rr, ww, int((cov & gt).sum()), int(gt.sum()))
        a = _cache[key]
        r, w, num, den = r + a[0], w + a[1], num + a[2], den + a[3]
    return r, w, num, den


def prf(r, w, num, den):
    P = r / (r + w) if r + w else 0.0
    C = num / den if den else 0.0
    return P, C, (2 * P * C / (P + C) if P + C else 0.0)


if __name__ == "__main__":
    print(f"내 방 {len(ALL)}장 (표본 A {len(A)}장에서 점수 기준을 정하고, 나머지 B {len(B)}장에서 검증). 모델: {', '.join(data)}")
    export = {"systems": list(data), "thrs": THRS, "curves": {}, "picked": {}}
    # (1) 곡선
    for ns in NAMESETS:
        print(f"\n=== 곡선 [{ns}] 점수 기준별 합계(옷+책+가방) 정밀도 / 덮은 비율, 35장 ===")
        print(f"{'모델':20}" + "".join(f"{t:>14.2f}" for t in THRS))
        for s in data:
            row = []
            pts = []
            for t in THRS:
                tot = [sum(x) for x in zip(*[score(s, ns, c, t, ALL) for c in CATS])]
                P, C, _ = prf(*tot)
                pts.append({"thr": t, "precision": round(P, 3), "coverage": round(C, 3), "right": tot[0], "wrong": tot[1]})
                row.append(f"{P * 100:5.0f}% /{C * 100:4.0f}%")
            export["curves"].setdefault(ns, {})[s] = pts
            print(f"{s:20}" + "".join(f"{x:>14}" for x in row))
    # (2) 자동 선택 + 검증
    for ns in NAMESETS:
        print(f"\n=== 자동 선택 [{ns}]: A 12장에서 카테고리별로 F(정밀도와 덮은 비율의 조화평균)가 최대인 점수 기준을 고르고 B 23장에서 검증 ===")
        print(f"{'모델':20}{'고른 기준(옷/책/가방)':>22}{'B 정밀도 (95% 구간)':>24}{'B 덮은 비율':>12}{'B 맞음/틀림':>14}{'35장 정밀도':>12}{'35장 덮음':>10}")
        for s in data:
            picks = {}
            for c in CATS:
                best = max(THRS, key=lambda t: prf(*score(s, ns, c, t, A))[2])
                picks[c] = best
            totB = [sum(x) for x in zip(*[score(s, ns, c, picks[c], B) for c in CATS])]
            totAll = [sum(x) for x in zip(*[score(s, ns, c, picks[c], ALL) for c in CATS])]
            PB, CB, _ = prf(*totB)
            PA, CA, _ = prf(*totAll)
            lo, hi = wilson(totB[0], totB[0] + totB[1])
            export["picked"].setdefault(ns, {})[s] = {"thr": picks, "B": {"precision": round(PB, 3), "coverage": round(CB, 3), "right": totB[0], "wrong": totB[1], "lo": round(lo, 3), "hi": round(hi, 3)},
                                                       "all": {"precision": round(PA, 3), "coverage": round(CA, 3), "right": totAll[0], "wrong": totAll[1]}}
            print(f"{s:20}{'/'.join(f'{picks[c]:.2f}' for c in CATS):>22}{PB * 100:11.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f}){CB * 100:11.0f}%{totB[0]:8d}/{totB[1]:<5d}{PA * 100:11.1f}%{CA * 100:9.0f}%")
    # (3) 카테고리별 (기본 이름, 자동 선택 기준) B 23장
    print("\n=== 카테고리별 (기본 이름, 자동 선택 기준, B 23장): 맞음/틀림 (덮은 비율) ===")
    print(f"{'모델':20}" + "".join(f"{c:>22}" for c in CATS))
    for s in data:
        cells = []
        for c in CATS:
            t = export["picked"]["기본 이름"][s]["thr"][c]
            r, w, num, den = score(s, "기본 이름", c, t, B)
            cells.append(f"{r:3d}/{w:3d} ({num / max(1, den) * 100:3.0f}%)")
        print(f"{s:20}" + "".join(f"{x:>22}" for x in cells))
    # (4) 웹 비교 화면용: 사진마다 정답 영역과 모델별 박스(기본 이름, 자동 선택 기준)
    export["photos"] = {}
    for p in ALL:
        W, H = next(iter(data.values()))[p]["size"]
        regions = {}
        for c in CATS:
            dw, dh, rects = ev.REGIONS[c].get(p, (1, 1, []))
            regions[c] = [[round(x0 / dw * W), round(y0 / dh * H), round(x1 / dw * W), round(y1 / dh * H)] for x0, y0, x1, y1 in rects]
        sysd = {}
        for s in data:
            sysd[s] = {c: [{"box": b["box"], "score": b["score"]} for b in boxes_of(s, p, NAMESETS["기본 이름"][c], export["picked"]["기본 이름"][s]["thr"][c])] for c in CATS}
        export["photos"][p] = {"size": [W, H], "sample": "A" if p in A else "B", "regions": regions, "systems": sysd}
    json.dump(export, open(OUT("compare_data.json"), "w", encoding="utf-8"), ensure_ascii=False)
