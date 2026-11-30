# -*- coding: utf-8 -*-
# 양자화 시험의 채점: fp32와 int8 결과(outputs/detections_fp32_check.json, detections_int8.json)에 recall_eval의 영역 채점을 똑같이 적용하고,
#   두 모델이 낸 박스가 서로 얼마나 같은지(같은 사진, 같은 질의에서 겹침 0.5 초과, 점수 0.30 이상)도 센다.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_analysis as ra  # noqa: E402
import recall_eval as ev  # noqa: E402
from merge import iou  # noqa: E402

ROOT = ra.ROOT
data = {t: json.load(open(os.path.join(ROOT, "outputs", f), encoding="utf-8")) for t, f in (("fp32", "detections_fp32_check.json"), ("int8", "detections_int8.json"))}
timing = json.load(open(os.path.join(ROOT, "outputs", "quantize_timing.json")))
print(f"질의당 시간 중앙값: fp32 {timing['median_sec']['fp32']:.2f}초, int8 {timing['median_sec']['int8']:.2f}초")
for cat, qn in (("clothes", "clothes"), ("book", "book"), ("bag", "bag")):
    for thr in (0.30, 0.20):
        row = []
        for tag in ("fp32", "int8"):
            ra.res.clear()
            ra.res.update(data[tag])
            r, w, cov = ev.evaluate(cat, f"{qn}@{thr}")
            row.append(f"{tag}: 맞음 {r:3d} 틀림 {w:3d} 덮음 {cov * 100:4.0f}%")
        print(f"[{cat}@{thr}] " + "  |  ".join(row))
# 박스 일치도 (점수 0.30 이상)
same = tot32 = tot8 = 0
for p in data["fp32"]:
    for q in data["fp32"][p]["q"]:
        a = [b for b in data["fp32"][p]["q"][q] if b["score"] >= 0.30]
        b8 = [b for b in data["int8"][p]["q"][q] if b["score"] >= 0.30]
        tot32 += len(a)
        tot8 += len(b8)
        same += sum(1 for x in a if any(iou(x["box"], y["box"]) > 0.5 for y in b8))
print(f"점수 0.30 이상 박스: fp32 {tot32}개, int8 {tot8}개, fp32 박스 중 int8에도 있는 것 {same}개 ({same / max(1, tot32) * 100:.0f}%)")
