# -*- coding: utf-8 -*-
# 양자화 시험: Grounding DINO tiny의 Linear 층을 8비트 정수로 바꾸고(동적 양자화, 학습 없음) 크기, 속도, 탐지 결과가 얼마나 변하는지 본다.
#   내 방 12장(rooms_recall 표본)에서 옷/책/가방 질의 3개를 같은 사진에 fp32와 int8로 번갈아 돌려 시간을 재고,
#   박스를 점수 0.15 이상으로 저장한 뒤 recall_eval의 영역 채점(맞는 박스/틀린 박스/덮은 비율)을 두 모델에 똑같이 적용한다.
#   저장: outputs/detections_int8.json (같은 모양의 detections_recall.json), outputs/quantize_timing.json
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect import detect, load_model
from merge import remove_duplicates
from pipeline import set_size

QUERIES = ["clothes", "book", "bag"]
photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))[::3]
processor, model = load_model()
set_size(processor, 400)


def size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1e6


torch.set_num_threads(os.cpu_count() or 4)
q_model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
print(f"모델 크기: fp32 {size_mb(model):.0f}MB -> int8 {size_mb(q_model):.0f}MB", flush=True)

out = {"fp32": {}, "int8": {}}
timing = {"fp32": [], "int8": []}
for n, name in enumerate(photos, 1):
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    for tag, m in (("fp32", model), ("int8", q_model)):
        out[tag][name] = {"size": list(image.size), "q": {}}
    for qname in QUERIES:
        for tag, m in (("fp32", model), ("int8", q_model)):
            t0 = time.time()
            found = [dict(d, category="q") for d in detect(image, [qname], processor, m, box_threshold=0.15)]
            timing[tag].append(time.time() - t0)
            out[tag][name]["q"][qname] = [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(found)]
    print(f"[{n}/{len(photos)}] {name}", flush=True)
for tag in out:
    json.dump(out[tag], open(os.path.join(ROOT, "outputs", f"detections_{'int8' if tag == 'int8' else 'fp32_check'}.json"), "w", encoding="utf-8"), ensure_ascii=False)
med = {t: sorted(v)[len(v) // 2] for t, v in timing.items()}
print(f"질의당 시간 중앙값: fp32 {med['fp32']:.2f}초, int8 {med['int8']:.2f}초")
json.dump({"median_sec": med, "all": timing}, open(os.path.join(ROOT, "outputs", "quantize_timing.json"), "w"))
