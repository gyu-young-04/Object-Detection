# -*- coding: utf-8 -*-
# 다른 탐지 모델 비교: OWLv2(google/owlv2-base-patch16-ensemble)를 내 방 12장(rooms_recall 표본)에 같은 질의로 돌려 저장한다.
#   OWLv2는 사진을 정사각형으로 패딩한 뒤 960x960으로 줄여 본다(Grounding DINO tiny는 해상도 400). 한 번의 사진 처리로 질의 여러 개를 함께 얻는다.
#   점수 척도가 Grounding DINO와 다르므로 점수 0.05 이상을 모두 저장하고 분석에서 기준을 바꿔 본다.
#   저장: outputs/detections_owlv2.json (detections_recall.json과 같은 모양: {사진: {size, seconds, q: {이름: [{score, box}]}}})
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_duplicates

MODEL_ID = "google/owlv2-base-patch16-ensemble"
QUERIES = ["clothes", "jacket", "book", "books", "bag", "handbag"]
THR = 0.05
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
WEB = "web" in sys.argv[1:]  # python run_owlv2.py web -> 웹 사진 40장(채점된 사진) + 나머지 카테고리 질의도 함께
REST = "rest" in sys.argv[1:]  # python run_owlv2.py rest -> 내 방 표본 12장을 뺀 나머지 23장
if "large" in sys.argv[1:]:  # python run_owlv2.py [web|rest] large -> OWLv2 large 모델(결과 파일 이름에 _large)
    MODEL_ID = "google/owlv2-large-patch14-ensemble"
SUFFIX = ("_large" if MODEL_ID.endswith("large-patch14-ensemble") else "")
IMG = 1008 if SUFFIX else 960  # 모델이 보는 정사각형 한 변: base(패치 16)는 960, large(패치 14)는 1008
if WEB:
    QUERIES = QUERIES + ["bottle", "shoes", "box"]
    E = os.path.join(ROOT, "docs", "eval")
    photos = []
    for dj in ["detections_labeled.json", "detections_labeled_new20.json", "detections_labeled_set2.json"]:
        for nm in json.load(open(os.path.join(E, dj), encoding="utf-8")):
            if nm not in {"web7.webp", "web8.webp"} and nm not in photos:
                photos.append(nm)
else:
    all_photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))
    photos = [n for n in all_photos if n not in all_photos[::3]] if REST else all_photos[::3]  # rest: 표본 12장을 뺀 나머지 23장
t0 = time.time()
processor = Owlv2Processor.from_pretrained(MODEL_ID)
model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID)
model.eval()
print(f"모델 로드 {time.time() - t0:.0f}초", flush=True)
out_path = os.path.join(ROOT, "outputs", f"detections_owlv2{SUFFIX}{'_web' if WEB else '_rest' if REST else ''}.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    W, H = image.size
    t1 = time.time()
    # 전처리기(scipy 필요)를 쓰지 않고 직접 한다: 정사각형으로 패딩(회색 0.5) -> 960x960 -> CLIP 평균/표준편차 정규화
    S = max(W, H)
    arr = np.full((S, S, 3), 0.5, dtype=np.float32)
    arr[:H, :W] = np.asarray(image, dtype=np.float32) / 255.0
    sq = Image.fromarray((arr * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR)
    px = (np.asarray(sq, dtype=np.float32) / 255.0 - MEAN) / STD
    pixel_values = torch.from_numpy(px.transpose(2, 0, 1)).unsqueeze(0)
    tok = processor.tokenizer(QUERIES, padding="max_length", max_length=16, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"], pixel_values=pixel_values)
    scores = torch.sigmoid(outputs.logits[0])  # (후보 박스 수, 질의 수)
    boxes = outputs.pred_boxes[0]  # (cx, cy, w, h), 패딩된 정사각형 기준 0~1
    xyxy = torch.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], dim=1) * S
    q = {qn: [] for qn in QUERIES}
    for j, qn in enumerate(QUERIES):
        for i in torch.nonzero(scores[:, j] >= THR).flatten().tolist():
            q[qn].append({"category": "q", "score": round(float(scores[i, j]), 3), "box": [round(float(v), 1) for v in xyxy[i].tolist()]})
    q = {qn: [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(v)] for qn, v in q.items()}
    results[name] = {"size": [W, H], "seconds": round(time.time() - t1, 1), "q": q}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t1:.0f}초, 박스 {sum(len(v) for v in q.values())}", flush=True)
print("완료")

