# -*- coding: utf-8 -*-
# 해상도 대조: OWLv2와 비교할 때 해상도 차이(OWLv2 960, DINO 400)가 섞이므로, Grounding DINO tiny를 짧은 변 800(모델 기본값)으로 같은 12장, 같은 질의 6개에 돌린다.
#   저장: outputs/detections_dino800.json (detections_recall.json과 같은 모양). 중간에 끊겨도 이어서 한다.
import json
import os
import sys
import time
import warnings

from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect import detect, load_model
from merge import remove_duplicates
from pipeline import set_size

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 800
QUERIES = ["clothes", "jacket", "book", "books", "bag", "handbag"]
all_photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
REST = len(sys.argv) > 2 and sys.argv[2] == "rest"  # python run_dino_res.py 800 rest -> 표본 12장을 뺀 나머지 23장
photos = [n for n in all_photos if n not in all_photos[::3]] if REST else all_photos[::3]
processor, model = load_model()
set_size(processor, SIZE)
out_path = os.path.join(ROOT, "outputs", f"detections_dino{SIZE}{'_rest' if REST else ''}.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    q = {}
    for qn in QUERIES:
        found = [dict(d, category="q") for d in detect(image, [qn], processor, model, box_threshold=0.15)]
        q[qn] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1), "q": q}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t0:.0f}초", flush=True)
print("완료")
