# -*- coding: utf-8 -*-
# E2: 사진 조각내기(타일) 시험. 사진 한 장을 겹치는 조각 4개(가로세로 60%, 서로 20% 겹침)로 나눠서, 조각마다 6개 카테고리를 하나씩 묻는다.
# 조각 경계에서 잘린 박스(조각 안쪽 가장자리에 붙은 박스)는 표시만 해 두고(truncated), 합치는 단계(e2_analysis.py)에서 버린다.
# tiny, 해상도 400(조각마다), 점수 0.30. 원래 사진 전체 결과는 이미 있는 채점 박스(docs/eval/detections_labeled*.json)를 쓴다.
import json
import os
import sys
import time
import warnings

from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect import detect, load_model
from merge import remove_duplicates
from pipeline import CORE_CATEGORIES, set_size

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
FRAC, EDGE = 0.6, 3  # 조각 크기(사진 대비), 안쪽 가장자리 판정 여유(픽셀)
photos = []
for dj in ["detections_labeled.json", "detections_labeled_new20.json", "detections_labeled_set2.json"]:
    for name in json.load(open(os.path.join(E, dj), encoding="utf-8")):
        if name not in CONTROL and name not in photos:
            photos.append(name)
print("사진", len(photos), "장, 조각 4개 x 카테고리", len(CORE_CATEGORIES), "개", flush=True)

processor, model = load_model()
set_size(processor, 400)
out_path = os.path.join(ROOT, "outputs", "detections_e2.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}  # 중간에 끊겨도 이어서 한다
t_all = time.time()
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    W, H = image.size
    tw, th = round(W * FRAC), round(H * FRAC)
    tiles = [(x, y) for y in (0, H - th) for x in (0, W - tw)]
    t0 = time.time()
    boxes = []
    for ti, (ox, oy) in enumerate(tiles):
        crop = image.crop((ox, oy, ox + tw, oy + th))
        for cat in CORE_CATEGORIES:
            for d in remove_duplicates(detect(crop, [cat], processor, model)):
                x1, y1, x2, y2 = d["box"]
                # 안쪽 가장자리(사진 가장자리가 아닌 조각 경계)에 붙었으면 잘린 박스로 본다
                trunc = ((ox > 0 and x1 <= EDGE) or (ox + tw < W and x2 >= tw - EDGE) or (oy > 0 and y1 <= EDGE) or (oy + th < H and y2 >= th - EDGE))
                boxes.append({"category": cat, "score": d["score"], "box": [round(x1 + ox, 1), round(y1 + oy, 1), round(x2 + ox, 1), round(y2 + oy, 1)], "tile": ti, "truncated": bool(trunc)})
    results[name] = {"size": [W, H], "seconds": round(time.time() - t0, 1), "boxes": boxes}
    print(f"[{n}/{len(photos)}] {name}: 박스 {len(boxes)}건 (잘림 {sum(b['truncated'] for b in boxes)}) {time.time() - t0:.0f}초", flush=True)
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print(f"완료 {time.time() - t_all:.0f}초")
