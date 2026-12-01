# -*- coding: utf-8 -*-
# OWLv2 이름 변형 시험: 내 방 12장에 옷/책/가방의 여러 이름을 질의 하나로 함께 돌려 저장한다(OWLv2는 질의가 늘어도 시간이 거의 안 는다).
#   저장: outputs/detections_owlv2_names.json (detections_recall.json과 같은 모양). 채점은 owl_eval.py 방식(recall_eval의 영역 채점)으로 한다.
import json
import os
import sys
import time
import warnings

from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect_owl import detect_owl, load_owl
from merge import remove_duplicates

QUERIES = ["clothes", "jacket", "coat", "sweater", "shirt", "pants", "hoodie", "clothing", "a pile of clothes",
           "book", "books", "notebook", "textbook", "magazine", "book on a shelf",
           "bag", "handbag", "tote bag", "backpack", "purse", "shopping bag", "paper bag"]
all_photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
REST = "rest" in sys.argv[1:]  # python run_owl_names.py rest -> 표본 12장을 뺀 나머지 23장 (12장에서 고른 이름이 새 사진에서도 통하는지)
photos = [n for n in all_photos if n not in all_photos[::3]] if REST else all_photos[::3]
processor, model = load_owl()
out = {}
for n, name in enumerate(photos, 1):
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    found = detect_owl(image, QUERIES, processor, model, min_score=0.05)
    out[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1),
                 "q": {q: [{"score": d["score"], "box": d["box"]} for d in remove_duplicates([dict(x, category="q") for x in found if x["category"] == q])] for q in QUERIES}}
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t0:.0f}초", flush=True)
json.dump(out, open(os.path.join(ROOT, "outputs", "detections_owlv2_names_rest.json" if REST else "detections_owlv2_names.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("완료")
