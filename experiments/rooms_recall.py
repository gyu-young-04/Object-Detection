# -*- coding: utf-8 -*-
# 내 방 사진에서 "놓친 물건"을 눈으로 세기 위한 이미지를 만든다 (재현율 측정용).
#   표본: 정렬한 35장 중 3장마다 1장(체계적 추출, 12장). 박스: 기본 파이프라인(점수 0.30) 최종 박스를 카테고리별 색과 번호로 그린다.
#   이 이미지를 보고 카테고리별로 "보이는 물건 수 / 박스가 덮은 물건 수"를 센다 (기록은 rooms_recall_save.py).
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_conflicts, remove_containers

CATS = ["clothes", "book", "bag", "bottle", "shoes", "box"]
COLOR = {"clothes": (230, 40, 40), "book": (30, 90, 230), "bag": (240, 150, 0), "bottle": (0, 170, 80), "shoes": (170, 40, 200), "box": (0, 170, 200)}
SHORT = {"clothes": "C", "book": "K", "bag": "G", "bottle": "B", "shoes": "S", "box": "X"}
res = json.load(open(os.path.join(ROOT, "outputs", "detections_rooms.json"), encoding="utf-8"))


def final_boxes(photo):
    dets = []
    for c in CATS:
        group = [{"category": c, "score": b["score"], "box": b["box"], "photo": photo, "kind": "t"} for b in res[photo]["boxes"][c]]
        dets += remove_containers(group, 0.8)
    dets += [{"category": "decoy", "score": b["score"], "box": b["box"], "photo": photo, "kind": "d"} for b in res[photo]["boxes"]["furn4"]]
    return [d for d in remove_conflicts(dets, 0.7) if d["kind"] == "t"]


photos = sorted(res)[::3]
out = os.path.join(ROOT, "outputs", "rooms_recall")
os.makedirs(out, exist_ok=True)
font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 20)
index = {}
for p in photos:
    path = os.path.join(ROOT, "data", p)
    if not os.path.exists(path):
        path = os.path.join(ROOT, "data", p + ".jpg")
    img = Image.open(path).convert("RGB")
    W, H = img.size
    sc = 1100 / max(W, H)
    img = img.resize((int(W * sc), int(H * sc)))
    dr = ImageDraw.Draw(img)
    boxes = sorted(final_boxes(p), key=lambda d: (d["category"], d["box"][0]))
    index[p] = []
    for i, d in enumerate(boxes, 1):
        x0, y0, x1, y1 = [v * sc for v in d["box"]]
        col = COLOR[d["category"]]
        dr.rectangle([x0, y0, x1, y1], outline=col, width=3)
        dr.rectangle([x0, y0, x0 + 62, y0 + 24], fill=col)
        dr.text((x0 + 2, y0), f"{SHORT[d['category']]}{i}", fill="white", font=font)
        index[p].append({"n": i, "category": d["category"], "score": round(d["score"], 2)})
    img.save(os.path.join(out, os.path.splitext(p)[0] + ".jpg"), quality=88)
    print(p, len(boxes), "박스")
json.dump(index, open(os.path.join(out, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
