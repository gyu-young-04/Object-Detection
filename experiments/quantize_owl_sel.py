# -*- coding: utf-8 -*-
# OWLv2 선택적 양자화: 앞선 시험(quantize_owl.py)은 모든 Linear 층을 8비트로 바꿨더니 점수가 쪼그라들었다(약 3배 작아짐).
#   점수를 만드는 머리 부분(class_head: 점수 이동/배율을 계산하는 Linear, box_head 등)은 정밀도가 필요할 수 있다는 가설로,
#   사진 이해 부분(vision_model)과 글 이해 부분(text_model)만 양자화하고 머리는 fp32로 둔다. 같은 내 방 12장, 질의 6개.
#   변형: "vision+text" (두 부분 양자화), "vision" (사진 부분만). 점수 기준을 바꾸지 않고(0.15~0.30 그대로) 쓸 수 있는지를 본다.
#   fp32와 변형을 같은 사진에 번갈아 돌려 시간을 재고, 박스는 outputs/detections_owlv2_int8sel.json({변형: {사진: ...}})에 저장한다.
#   채점: python experiments\owl_eval.py (파일 인자는 owl_eval.py 설명 참고) 또는 quantize_owl_sel_eval.py
import copy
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


def quant(mod):
    return torch.ao.quantization.quantize_dynamic(mod, {torch.nn.Linear}, dtype=torch.qint8)


variants = {}
m1 = copy.deepcopy(model)
m1.owlv2.vision_model = quant(m1.owlv2.vision_model)
m1.owlv2.text_model = quant(m1.owlv2.text_model)
variants["vision+text"] = m1
m2 = copy.deepcopy(model)
m2.owlv2.vision_model = quant(m2.owlv2.vision_model)
variants["vision"] = m2
print(f"모델 크기: fp32 {size_mb(model):.0f}MB, vision+text {size_mb(m1):.0f}MB, vision {size_mb(m2):.0f}MB", flush=True)
timing = {"fp32": [], **{k: [] for k in variants}}
out = {k: {} for k in variants}
for n, name in enumerate(photos, 1):
    image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
    for tag, m in [("fp32", model)] + list(variants.items()):
        t0 = time.time()
        found = detect_owl(image, QUERIES, processor, m, min_score=0.05)
        timing[tag].append(time.time() - t0)
        if tag != "fp32":
            out[tag][name] = {"size": list(image.size), "seconds": round(timing[tag][-1], 1),
                              "q": {q: [{"score": d["score"], "box": d["box"]} for d in remove_duplicates([dict(x, category="q") for x in found if x["category"] == q])] for q in QUERIES}}
    print(f"[{n}/{len(photos)}] {name}: " + " / ".join(f"{t} {v[-1]:.1f}초" for t, v in timing.items()), flush=True)
for k, v in out.items():
    json.dump(v, open(os.path.join(ROOT, "outputs", f"detections_owlv2_int8sel_{k.replace('+', '_')}.json"), "w", encoding="utf-8"), ensure_ascii=False)
med = {t: sorted(v)[len(v) // 2] for t, v in timing.items()}
print("사진당 시간 중앙값: " + ", ".join(f"{t} {v:.1f}초" for t, v in med.items()))
