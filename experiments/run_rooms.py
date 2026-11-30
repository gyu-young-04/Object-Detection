# -*- coding: utf-8 -*-
# 내 방 사진(room1_*, room2_*) 35장에 기본 설정(카테고리 6개 하나씩, 점수 0.30)과 미끼 묶음(furn4, 질의 1번)을 돌려 저장한다.
#   tiny, 해상도 400. 표시 기준(점수 0.40, 0.50, 카테고리별)과 큰 박스 제거는 저장된 박스에 나중에 적용한다.
#   저장: outputs/detections_rooms.json {사진: {seconds, boxes: {카테고리: [{score, box}], furn4: [...]}}}, 중간에 끊겨도 이어서 한다.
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

DECOY = ["cushion", "blanket", "comforter", "shelf"]  # furn4 (E1d와 같은 묶음)
photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
print("내 방 사진", len(photos), "장", flush=True)
processor, model = load_model()
set_size(processor, 400)
out_path = os.path.join(ROOT, "outputs", "detections_rooms.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
t_all = time.time()
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    boxes = {}
    for cat in CORE_CATEGORIES:
        found = [dict(d, category=cat) for d in detect(image, [cat], processor, model)]  # pipeline.py와 같게 요청한 이름으로 통일
        boxes[cat] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    found = [dict(d, category="decoy") for d in detect(image, DECOY, processor, model)]
    boxes["furn4"] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1), "boxes": boxes}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: 기본 박스 {sum(len(boxes[c]) for c in CORE_CATEGORIES)}건, 미끼 {len(boxes['furn4'])}건 {time.time() - t0:.0f}초", flush=True)
print(f"완료 {time.time() - t_all:.0f}초")
