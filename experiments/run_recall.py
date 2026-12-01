# -*- coding: utf-8 -*-
# 재현율 개선 시험: 내 방 사진 12장(rooms_recall.py와 같은 표본)에 옷/책/가방의 여러 이름과 묶음 질의를 낮은 점수(0.15)까지 돌려 저장한다.
#   점수 기준(0.15~0.30)과 이름 합치기, 순서는 저장된 박스에 나중에 적용한다(분석: recall_analysis.py).
#   tiny, 해상도 400. 라벨은 요청한 이름으로 통일하므로 text_threshold는 결과에 영향이 없다(0.25 고정).
#   저장: outputs/detections_recall.json {사진: {size, seconds, q: {질의이름: [{score, box}]}}}, 중간에 끊겨도 이어서 한다.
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

# 질의 이름 -> 모델에 넣는 문장(여러 단어는 한 번의 질의로 묶음)
QUERIES = {
    # 책
    "book": "book", "books": "books", "notebook": "notebook", "textbook": "textbook", "book+notebook+textbook": "book. notebook. textbook",
    # 옷
    "clothes": "clothes", "jacket": "jacket", "shirt": "shirt", "pants": "pants", "hoodie": "hoodie", "coat": "coat",
    "clothing": "clothing", "sweater": "sweater", "jeans": "jeans", "jacket+shirt+pants+hoodie": "jacket. shirt. pants. hoodie",
    # 가방
    "bag": "bag", "handbag": "handbag", "tote bag": "tote bag", "backpack": "backpack", "purse": "purse", "bag+handbag+backpack": "bag. handbag. backpack",
}
BOX_THR = 0.15
all_photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
REST = len(sys.argv) > 1 and sys.argv[1] == "rest"  # python run_recall.py rest -> 표본 12장을 뺀 나머지 23장, 질의는 headline에 쓰는 6개만
if REST:
    photos = [n for n in all_photos if n not in all_photos[::3]]
    QUERIES = {k: QUERIES[k] for k in ["clothes", "jacket", "book", "books", "bag", "handbag"]}
else:
    photos = all_photos[::3]
print(f"사진 {len(photos)}장, 사진당 질의 {len(QUERIES)}번", flush=True)
processor, model = load_model()
set_size(processor, 400)
out_path = os.path.join(ROOT, "outputs", "detections_recall_rest.json" if REST else "detections_recall.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
t_all = time.time()
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    q = {}
    for qname, phrase in QUERIES.items():
        found = [dict(d, category="q") for d in detect(image, phrase.split(". "), processor, model, box_threshold=BOX_THR)]
        q[qname] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1), "q": q}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t0:.0f}초", flush=True)
print(f"완료 {time.time() - t_all:.0f}초")
