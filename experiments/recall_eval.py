# -*- coding: utf-8 -*-
# 재현율 개선 시험의 채점(책, 옷, 가방): 사진마다 "그 카테고리 물건이 있는 영역"을 채점자(Claude)가 눈으로 직사각형으로 표시해 두고(아래 REGIONS, rooms_recall 이미지 기준 픽셀),
#   박스가 영역 안에 (넓이의 50% 이상) 들어 있으면 맞는 박스, 아니면 틀린 박스로 센다. 그 카테고리가 없는 사진의 박스는 모두 틀림.
#   재현율 = 영역 넓이 중 맞는 박스들의 합집합이 덮은 비율. 박스 하나가 무더기 전체를 덮어도, 물건 하나씩 덮어도 같은 잣대다.
#   영역은 거칠게 그린 것이라 몇 %p의 오차가 있고, 무더기 안 개별 물건 수는 따로 세지 않는다(박스 수 "맞는 박스"로 참고).
# 사용: python experiments\recall_eval.py [book|clothes|bag]
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_analysis import boxes, res  # noqa: E402

# (사진: (표시 이미지 가로, 세로, [영역 x0,y0,x1,y1 픽셀])) — 표시 이미지는 긴 변 1100px로 줄인 rooms_recall 이미지
REGIONS = {
    "book": {
        "room1_04.jpg": (1100, 825, [(308 / 760 * 1100, 255 / 570 * 825, 405 / 760 * 1100, 360 / 570 * 825), (400 / 760 * 1100, 245 / 570 * 825, 475 / 760 * 1100, 340 / 570 * 825),
                                      (322 / 760 * 1100, 395 / 570 * 825, 420 / 760 * 1100, 530 / 570 * 825)]),
        "room1_10.jpg": (825, 1100, [(0.35 * 825, 0.22 * 1100, 0.62 * 825, 0.38 * 1100), (0.62 * 825, 0.21 * 1100, 0.86 * 825, 0.36 * 1100),
                                      (0.38 * 825, 0.41 * 1100, 0.61 * 825, 0.55 * 1100), (0.63 * 825, 0.54 * 1100, 0.84 * 825, 0.67 * 1100),
                                      (0.41 * 825, 0.70 * 1100, 0.62 * 825, 0.85 * 1100), (0.64 * 825, 0.83 * 1100, 0.81 * 825, 0.94 * 1100)]),
        "room2_16.jpg": (825, 1100, [(305, 665, 395, 720), (795, 475, 825, 510)]),
    },
    "clothes": {
        "room1_01.jpg": (1100, 825, [(0, 615, 250, 825), (450, 415, 780, 825), (738, 705, 910, 825)]),
        "room1_07.jpg": (825, 1100, [(0, 715, 120, 1000), (185, 320, 640, 760), (515, 495, 825, 1100)]),
        "room1_13.jpg": (1100, 825, [(22, 300, 288, 606), (285, 290, 525, 578), (0, 620, 210, 825), (620, 90, 950, 500), (675, 320, 1040, 825)]),
        "room2_01.jpg": (1100, 825, [(30, 215, 415, 485), (0, 480, 380, 825)]),
        "room2_04.jpg": (1100, 825, [(865, 260, 1100, 825)]),
        "room2_07.jpg": (825, 1100, [(0, 430, 440, 770), (400, 330, 600, 830), (190, 730, 520, 900), (480, 870, 700, 1100)]),
        "room2_10.jpg": (825, 1100, [(0, 520, 250, 760), (180, 395, 400, 870), (0, 810, 400, 1100), (370, 900, 530, 1100)]),
        "room2_16.jpg": (825, 1100, [(0, 190, 140, 520), (0, 500, 210, 800), (150, 640, 540, 1100), (485, 400, 590, 560)]),
        "room2_19.jpg": (825, 1100, [(0, 500, 825, 850), (170, 885, 475, 1100), (650, 850, 825, 1100)]),
    },
    "bag": {
        "room1_07.jpg": (825, 1100, [(215, 900, 360, 1040)]),
        "room1_10.jpg": (825, 1100, [(205, 920, 400, 1090)]),
        "room1_13.jpg": (1100, 825, [(575, 580, 640, 665), (605, 455, 640, 520)]),
        "room2_07.jpg": (825, 1100, [(745, 480, 825, 620), (440, 490, 585, 570)]),
        "room2_10.jpg": (825, 1100, [(500, 235, 645, 640)]),
        "room2_13.jpg": (1100, 825, [(830, 760, 1100, 825)]),
        "room2_16.jpg": (825, 1100, [(210, 70, 330, 380)]),
    },
}
G = 400


def to_mask(rects, W, H):
    m = np.zeros((G, G), bool)
    for x0, y0, x1, y1 in rects:
        m[max(0, int(y0 / H * G)):min(G, int(y1 / H * G)), max(0, int(x0 / W * G)):min(G, int(x1 / W * G))] = True
    return m


def evaluate(cat, cfg):
    right = wrong = 0
    num = den = 0
    for p, r in res.items():
        W, H = r["size"]
        dw, dh, rects = REGIONS[cat].get(p, (1, 1, []))
        gt = to_mask([(x0 / dw * W, y0 / dh * H, x1 / dw * W, y1 / dh * H) for x0, y0, x1, y1 in rects], W, H)
        covered = np.zeros((G, G), bool)
        for d in boxes(p, cfg):
            bm = to_mask([d["box"]], W, H)
            if (bm & gt).sum() / max(1, bm.sum()) >= 0.5:
                right += 1
                covered |= bm & gt
            else:
                wrong += 1
        num += (covered & gt).sum()
        den += gt.sum()
    return right, wrong, num / den


UNIONS = {
    "book": ["book&books", "books&notebook", "book&books&notebook&textbook"],
    "clothes": ["clothes&clothing", "jacket&coat", "jacket&shirt&pants&hoodie", "jacket&coat&shirt&pants&hoodie&sweater&jeans",
                "clothes&jacket&shirt&pants&hoodie", "clothes&clothing&jacket&coat&shirt&pants&hoodie&sweater&jeans"],
    "bag": ["bag&handbag", "bag&handbag&backpack", "bag&handbag&tote bag&backpack&purse"],
}
if __name__ == "__main__":
    from recall_analysis import GROUPS
    cats = sys.argv[1:] or ["book", "clothes", "bag"]
    for cat in cats:
        print(f"\n[{cat}] 열: 맞는 박스 / 틀린 박스 / 박스 정밀도 / 영역 덮은 비율(재현율)")
        for thr in (0.30, 0.25, 0.20, 0.15):
            for nm in GROUPS[cat] + UNIONS[cat]:
                cfg = f"{nm}@{thr}"
                r, w, cov = evaluate(cat, cfg)
                pr = r / (r + w) if r + w else float("nan")
                print(f"{cfg:70} {r:3d} / {w:3d}  정밀도 {pr * 100:5.1f}%  재현율 {cov * 100:5.1f}%")
