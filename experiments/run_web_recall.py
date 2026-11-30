# -*- coding: utf-8 -*-
# 재현율 개선 시험의 일반화 확인: 내 방 사진에서 좋았던 이름/점수 기준(jacket, books, handbag 등)을 웹 사진 40장(채점된 사진)에도 돌려 저장한다.
#   tiny, 해상도 400, 점수 0.20 이상(0.30 이상은 나중에 잘라 쓴다). 라벨은 요청한 이름으로 통일하므로 text_threshold는 영향 없음.
#   저장: outputs/detections_web_recall.json {사진: {size, seconds, q: {이름: [{score, box}]}}}, 중간에 끊겨도 이어서 한다.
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
from pipeline import set_size

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
QUERIES = ["clothes", "jacket", "coat", "sweater", "clothing", "book", "books", "notebook", "bag", "handbag", "tote bag"]
BOX_THR = 0.20
photos = []
for dj in ["detections_labeled.json", "detections_labeled_new20.json", "detections_labeled_set2.json"]:
    for name in json.load(open(os.path.join(E, dj), encoding="utf-8")):
        if name not in CONTROL and name not in photos:
            photos.append(name)
print(f"사진 {len(photos)}장, 사진당 질의 {len(QUERIES)}번", flush=True)
processor, model = load_model()
set_size(processor, 400)
out_path = os.path.join(ROOT, "outputs", "detections_web_recall.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
t_all = time.time()
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    q = {}
    for qname in QUERIES:
        found = [dict(d, category="q") for d in detect(image, [qname], processor, model, box_threshold=BOX_THR)]
        q[qname] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1), "q": q}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t0:.0f}초", flush=True)
print(f"완료 {time.time() - t_all:.0f}초")
