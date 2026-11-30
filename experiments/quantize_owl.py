# -*- coding: utf-8 -*-
# OWLv2 양자화 시험: Linear 층을 8비트 정수로 바꾸고(동적 양자화) 내 방 12장, 질의 6개에서 크기, 속도, 탐지 결과를 fp32와 비교한다.
#   fp32와 int8을 같은 사진에 번갈아 돌려 시간을 재고(사진 한 장 = 질의 6개 함께), int8 박스는 outputs/detections_owlv2_int8.json에 저장한다.
#   채점은 python experiments\owl_eval.py detections_owlv2_int8.json (fp32 기준표는 detections_owlv2.json)
import io
import json
import os
import sys
import time
import warnings

import torch
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect_owl import detect_owl, load_owl
from merge import remove_duplicates

QUERIES = ["clothes", "jacket", "book", "books", "bag", "handbag"]
photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))[::3]
processor, model = load_owl()


def size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1e6


q_model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
print(f"모델 크기: fp32 {size_mb(model):.0f}MB -> int8 {size_mb(q_model):.0f}MB", flush=True)
timing = {"fp32": [], "int8": []}
out = {}
for n, name in enumerate(photos, 1):
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    for tag, m in (("fp32", model), ("int8", q_model)):
        t0 = time.time()
        found = detect_owl(image, QUERIES, processor, m, min_score=0.05)
        timing[tag].append(time.time() - t0)
        if tag == "int8":
            out[name] = {"size": list(image.size), "seconds": round(timing[tag][-1], 1),
                         "q": {q: [{"score": d["score"], "box": d["box"]} for d in remove_duplicates([dict(x, category="q") for x in found if x["category"] == q])] for q in QUERIES}}
    print(f"[{n}/{len(photos)}] {name}: fp32 {timing['fp32'][-1]:.1f}초 / int8 {timing['int8'][-1]:.1f}초", flush=True)
json.dump(out, open(os.path.join(ROOT, "outputs", "detections_owlv2_int8.json"), "w", encoding="utf-8"), ensure_ascii=False)
med = {t: sorted(v)[len(v) // 2] for t, v in timing.items()}
print(f"사진당 시간 중앙값: fp32 {med['fp32']:.1f}초, int8 {med['int8']:.1f}초")
