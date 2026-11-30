# -*- coding: utf-8 -*-
# 변형 시험: 같은 40장에서 (1) 카테고리 이름(프롬프트) 표현을 바꿔 보고 (2) text_threshold를 바꿔 본다. tiny, 해상도 400, box_threshold 0.30.
#   (2)는 모델을 한 번만 돌리고 후처리의 text_threshold만 바꿔서 여러 값을 얻는다(forward 1번 = 질의 1번 시간).
#   저장: outputs/detections_variants.json {사진: {"prompt": {변형: [박스]}, "text": {카테고리: {text_thr: [박스]}}}}, 중간에 끊겨도 이어서 한다.
import json
import os
import sys
import time
import warnings

import torch
from PIL import Image

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from detect import load_model
from merge import remove_duplicates
from pipeline import CORE_CATEGORIES, set_size

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
BOX_THR = 0.30
TEXT_THRS = [0.10, 0.15, 0.25, 0.35, 0.45]  # 0.25가 기본값
# 카테고리 이름 변형 (기본 이름은 text 단계에서 이미 질의하므로 여기엔 변형만 둔다)
PROMPTS = {
    "book": ["books", "textbook"],
    "bag": ["backpack", "handbag", "tote bag"],
    "bottle": ["plastic bottle", "water bottle", "bottles"],
    "shoes": ["sneakers", "a pair of shoes"],
    "box": ["cardboard box", "boxes", "paper box"],
}
photos = []
for dj in ["detections_labeled.json", "detections_labeled_new20.json", "detections_labeled_set2.json"]:
    for name in json.load(open(os.path.join(E, dj), encoding="utf-8")):
        if name not in CONTROL and name not in photos:
            photos.append(name)
n_fwd = len(CORE_CATEGORIES) + sum(len(v) for v in PROMPTS.values())
print(f"사진 {len(photos)}장, 사진당 forward {n_fwd}번", flush=True)

processor, model = load_model()
set_size(processor, 400)


def forward(image, phrase):
    inputs = processor(images=image, text=phrase + ".", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    return inputs, outputs, image.size[::-1]


def post(inputs, outputs, size, text_thr):
    r = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=BOX_THR, text_threshold=text_thr, target_sizes=[size])[0]
    labels = r.get("text_labels", r["labels"])
    out = [{"label": lb, "score": round(float(s), 3), "box": [round(float(v), 1) for v in b.tolist()]} for b, s, lb in zip(r["boxes"], r["scores"], labels)]
    return out


def dedup(boxes):
    # pipeline.py(detect_progressive)와 같게: 모델이 낸 라벨과 상관없이 요청한 이름 하나로 통일하고(라벨이 빈 박스도 남긴다),
    # 같은 물건의 중복은 기존 규칙(겹침 0.5)으로 제거한다.
    kept = [{"category": "q", "score": b["score"], "box": b["box"]} for b in boxes]
    return remove_duplicates(kept)


out_path = os.path.join(ROOT, "outputs", "detections_variants.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
t_all = time.time()
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t0 = time.time()
    text_res, prompt_res = {}, {}
    for cat in CORE_CATEGORIES:
        inputs, outputs, size = forward(image, cat)
        raw_counts = {}
        text_res[cat] = {}
        for thr in TEXT_THRS:
            full = post(inputs, outputs, size, thr)
            text_res[cat][str(thr)] = [{"score": d["score"], "box": d["box"]} for d in dedup(full)]
            raw_counts[str(thr)] = (len(full), sum(1 for b in full if not b["label"].strip()))
        text_res[cat]["_raw"] = raw_counts  # (후처리 전 박스 수, 빈 라벨 수)
    for cat, variants in PROMPTS.items():
        for v in variants:
            inputs, outputs, size = forward(image, v)
            full = post(inputs, outputs, size, 0.25)
            prompt_res[v] = {"category": cat, "boxes": [{"score": d["score"], "box": d["box"]} for d in dedup(full)],
                             "raw": [len(full), sum(1 for b in full if not b["label"].strip())]}  # (박스 수, 빈 라벨 수)
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t0, 1), "text": text_res, "prompt": prompt_res}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t0:.0f}초", flush=True)
print(f"완료 {time.time() - t_all:.0f}초")
