# -*- coding: utf-8 -*-
# 발표자료와 보고서에 쓰는 그림을 만든다: 같은 사진에서 모델별 박스(정답 영역 노란 점선, 맞는 박스 초록, 틀린 박스 빨강).
#   입력: outputs/compare_data.json (model_compare.py가 만든다), data/ 사진. 출력: 지정한 폴더에 fig_dino.jpg, fig_owl.jpg, fig_large.jpg (책장 부분만 잘라 저장)
# 사용: python experiments\build_deck_figs.py <출력 폴더> [사진 이름] [카테고리]
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
photo = sys.argv[2] if len(sys.argv) > 2 else "room1_15.jpg"
cat = sys.argv[3] if len(sys.argv) > 3 else "book"
CROP = (540, 0, 1500, 1450)  # room1_15.jpg의 책장 부분 (x0, y0, x1, y1)
d = json.load(open(os.path.join(ROOT, "outputs", "compare_data.json"), encoding="utf-8"))
ph = d["photos"][photo]
W, H = ph["size"]
img0 = Image.open(os.path.join(ROOT, "data", photo)).convert("RGB")
assert img0.size == (W, H), (img0.size, W, H)
S = 300
GREEN, RED, YEL = (34, 160, 90), (214, 60, 50), (250, 200, 30)


def mask(boxes):
    m = Image.new("L", (S, S), 0)
    dr = ImageDraw.Draw(m)
    for x0, y0, x1, y1 in boxes:
        dr.rectangle([x0 / W * S, y0 / H * S, x1 / W * S, y1 / H * S], fill=1)
    return np.array(m, bool)


def dashed(dr, box, color, width, dash=18, gap=10):
    x0, y0, x1, y1 = box
    for ax, ay, bx, by in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
        L = max(abs(bx - ax), abs(by - ay))
        for i in range(int(L // (dash + gap)) + 1):
            s, e = i * (dash + gap) / L, min(1, (i * (dash + gap) + dash) / L)
            dr.line([(ax + (bx - ax) * s, ay + (by - ay) * s), (ax + (bx - ax) * e, ay + (by - ay) * e)], fill=color, width=width)


gt = mask(ph["regions"][cat])
for system, tag in [("DINO 800", "dino"), ("OWLv2 base", "owl"), ("OWLv2 large", "large")]:
    img = img0.copy()
    dr = ImageDraw.Draw(img, "RGBA")
    for r in ph["regions"][cat]:
        dr.rectangle(r, fill=YEL + (40,))
        dashed(dr, r, YEL, 5)
    right = wrong = 0
    for b in ph["systems"][system][cat]:
        ok = (mask([b["box"]]) & gt).sum() / max(1, mask([b["box"]]).sum()) >= 0.5
        right, wrong = right + ok, wrong + (not ok)
        dr.rectangle(b["box"], outline=GREEN if ok else RED, width=6)
    img.crop(CROP).save(os.path.join(OUT, f"fig_{tag}.jpg"), quality=88)
    print(system, "맞음", right, "틀림", wrong)
