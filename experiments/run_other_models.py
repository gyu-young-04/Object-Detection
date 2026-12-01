# -*- coding: utf-8 -*-
# 다른 모델 계열 비교: MM-Grounding-DINO(Grounding DINO 구조에 학습 데이터를 더 쓴 것)와 OmDet-Turbo(속도를 노린 다른 계열)를
#   같은 사진, 같은 질의로 돌려 저장한다. 저장 모양은 detections_recall.json과 같다: {사진: {size, seconds, q: {이름: [{score, box}]}}}
# 사용: python experiments\run_other_models.py mmgdino|omdet rooms35|web
#   rooms35 = 내 방 35장(질의 6개), web = 웹 40장(채점된 사진, 질의 9개). 점수 0.05 이상을 모두 저장하고 분석에서 기준을 바꾼다.
#   mmgdino는 Grounding DINO와 같은 방식(질의를 하나씩, 해상도 짧은 변 400)으로, omdet는 질의를 함께 한 번에(해상도 640 고정) 넣는다.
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
from merge import remove_duplicates

MODEL, SET = sys.argv[1], sys.argv[2]
if MODEL == "mmgdino" and "--force" not in sys.argv:
    # 이 환경(transformers 5.17)에서는 MM-Grounding-DINO가 폭이 거의 0인 박스를 낸다. 가중치는 빠짐없이 불러와지는데(missing_keys 0)
    # 모델이 내는 원래 박스(pred_boxes)부터 퇴화해 있어서 후처리 문제가 아니다. 원인을 못 찾았으므로 성능 비교에 쓰지 않고 실행도 막는다.
    print("mmgdino는 이 환경에서 박스가 깨져서 건너뜀 (--force로 강제 실행)")
    sys.exit(0)
IDS = {"mmgdino": "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det", "omdet": "omlab/omdet-turbo-swin-tiny-hf"}
QUERIES = ["clothes", "jacket", "book", "books", "bag", "handbag"]
THR = 0.05
if SET == "web":
    QUERIES = QUERIES + ["bottle", "shoes", "box"]
    E = os.path.join(ROOT, "docs", "eval")
    photos = []
    for dj in ["detections_labeled.json", "detections_labeled_new20.json", "detections_labeled_set2.json"]:
        for nm in json.load(open(os.path.join(E, dj), encoding="utf-8")):
            if nm not in {"web7.webp", "web8.webp"} and nm not in photos:
                photos.append(nm)
else:
    photos = sorted(n for n in os.listdir(os.path.join(ROOT, "data")) if n.startswith(("room1_", "room2_")))

t0 = time.time()
if MODEL == "mmgdino":
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from pipeline import set_size
    processor = AutoProcessor.from_pretrained(IDS[MODEL])
    model = AutoModelForZeroShotObjectDetection.from_pretrained(IDS[MODEL]).eval()
    set_size(processor, 400)
else:
    from transformers import AutoProcessor, OmDetTurboForObjectDetection
    processor = AutoProcessor.from_pretrained(IDS[MODEL])
    model = OmDetTurboForObjectDetection.from_pretrained(IDS[MODEL]).eval()
print(f"모델 로드 {time.time() - t0:.0f}초", flush=True)


def run_mmgdino(image):
    q = {}
    for qn in QUERIES:
        inputs = processor(images=image, text=qn + ".", return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
        res = processor.post_process_grounded_object_detection(out, inputs.input_ids, threshold=THR, text_threshold=0.0, target_sizes=[image.size[::-1]])[0]
        q[qn] = [{"category": "q", "score": round(float(s), 3), "box": [round(float(v), 1) for v in b.tolist()]} for b, s in zip(res["boxes"], res["scores"])]
    return q


def run_omdet(image):
    inputs = processor(image, text=QUERIES, task="Detect " + ", ".join(QUERIES) + ".", return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    res = processor.post_process_grounded_object_detection(out, target_sizes=[image.size[::-1]], text_labels=QUERIES, threshold=THR, nms_threshold=1.0)[0]
    q = {qn: [] for qn in QUERIES}
    labels = res.get("text_labels", res["labels"])
    for b, s, lab in zip(res["boxes"], res["scores"], labels):
        q[lab if isinstance(lab, str) else QUERIES[int(lab)]].append({"category": "q", "score": round(float(s), 3), "box": [round(float(v), 1) for v in b.tolist()]})
    return q


run = run_mmgdino if MODEL == "mmgdino" else run_omdet
out_path = os.path.join(ROOT, "outputs", f"detections_{MODEL}_{SET}.json")
results = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
for n, name in enumerate(photos, 1):
    if name in results:
        continue
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    t1 = time.time()
    q = {k: [{"score": d["score"], "box": d["box"]} for d in remove_duplicates(v)] for k, v in run(image).items()}
    results[name] = {"size": list(image.size), "seconds": round(time.time() - t1, 1), "q": q}
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{n}/{len(photos)}] {name}: {time.time() - t1:.0f}초, 박스 {sum(len(v) for v in q.values())}", flush=True)
print("완료")
