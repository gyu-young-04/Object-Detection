# -*- coding: utf-8 -*-
# OWLv2 선택 양자화 채점: fp32와, 머리를 fp32로 둔 int8 두 변형(vision+text, vision)을 같은 점수 기준(옷 0.15, 책 0.20, 가방 0.25)으로 비교한다.
#   앞선 전체 양자화(owlv2_int8_results.txt)는 점수가 약 3배 쪼그라들어 같은 기준을 쓸 수 없었다. 선택 양자화에서는 그 문제가 사라지는지 본다.
#   내 방 12장(quantize_owl_sel.py가 돌린 사진), 영역 채점. 크기와 시간은 quantize_owl_sel.py 출력(outputs\qsel.log)에서 옮겨 적는다.
# 사용: python experiments\quantize_sel_eval.py
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_analysis as ra  # noqa: E402
import recall_eval as ev  # noqa: E402

ROOT = ra.ROOT
FILES = {"fp32 (원래)": "detections_owlv2.json", "int8: 사진+글 부분": "detections_owlv2_int8sel_vision_text.json", "int8: 사진 부분만": "detections_owlv2_int8sel_vision.json"}
CFG = {"clothes": ("clothes", 0.15), "book": ("book", 0.20), "bag": ("bag", 0.25)}
print("내 방 12장, 영역 채점. 점수 기준은 fp32에서 정한 값 그대로 (옷 0.15 / 책 0.20 / 가방 0.25)")
print(f"{'변형':20}" + "".join(f"{c:>22}" for c in CFG) + f"{'합계 정밀도':>12}{'합계 맞는 박스':>14}")
for tag, fn in FILES.items():
    data = json.load(open(os.path.join(ROOT, "outputs", fn), encoding="utf-8"))
    cells, R, W = [], 0, 0
    for cat, (nm, thr) in CFG.items():
        ra.res.clear()
        ra.res.update(data)
        r, w, cov = ev.evaluate(cat, f"{nm}@{thr}")
        cells.append(f"{r:3d}/{w:3d} ({cov * 100:3.0f}%)")
        R, W = R + r, W + w
    print(f"{tag:20}" + "".join(f"{x:>22}" for x in cells) + f"{R / max(1, R + W) * 100:11.1f}%{R:>14}")
# 점수가 쪼그라드는지: 같은 사진의 가장 높은 점수(질의 clothes, book, bag)의 중앙값
print("\n최고 점수의 중앙값(점수가 쪼그라들었는지)")
for tag, fn in FILES.items():
    data = json.load(open(os.path.join(ROOT, "outputs", fn), encoding="utf-8"))
    for q in ("clothes", "book", "bag"):
        mx = sorted(max([b["score"] for b in r["q"][q]] or [0]) for r in data.values())
        print(f"  {tag:20} {q:8} {mx[len(mx) // 2]:.3f}")
