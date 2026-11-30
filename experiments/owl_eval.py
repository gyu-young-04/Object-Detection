# -*- coding: utf-8 -*-
# OWLv2 채점: outputs/detections_owlv2.json에 recall_eval의 영역 채점(맞는 박스/틀린 박스/덮은 비율)을 점수 기준마다 적용하고,
#   같은 12장에서 Grounding DINO tiny(점수 척도가 다름)의 비슷한 지점과 비교하려고 박스 수를 맞춘 지점도 보여 준다.
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_analysis as ra  # noqa: E402
import recall_eval as ev  # noqa: E402

ROOT = ra.ROOT
SRC = sys.argv[1] if len(sys.argv) > 1 else "detections_owlv2.json"  # 비교할 모델 결과 파일 (outputs 폴더), 예: detections_dino800.json
owl = json.load(open(os.path.join(ROOT, "outputs", SRC), encoding="utf-8"))
dino = json.load(open(os.path.join(ROOT, "outputs", "detections_recall.json"), encoding="utf-8"))
secs = sorted(r["seconds"] for r in owl.values())
print(f"{SRC}: 사진 {len(owl)}장, 사진당 시간 중앙값 {secs[len(secs) // 2]:.0f}초 (질의 6개)")
PAIRS = {"clothes": ["clothes", "jacket"], "book": ["book", "books"], "bag": ["bag", "handbag"]}
THRS = (0.05, 0.08, 0.10, 0.15, 0.20, 0.30)
for cat, names in PAIRS.items():
    print(f"\n[{cat}] {SRC} (맞는 박스 / 틀린 박스 / 정밀도 / 덮은 비율)")
    for nm in names:
        for thr in THRS:
            ra.res.clear()
            ra.res.update(owl)
            r, w, cov = ev.evaluate(cat, f"{nm}@{thr}")
            print(f"  {nm}@{thr:<5} {r:3d} / {w:3d}  정밀도 {r / max(1, r + w) * 100:5.1f}%  덮음 {cov * 100:5.1f}%")
    print(f"[{cat}] Grounding DINO tiny 참고")
    for nm in names:
        for thr in (0.30, 0.20, 0.15):
            ra.res.clear()
            ra.res.update(dino)
            r, w, cov = ev.evaluate(cat, f"{nm}@{thr}")
            print(f"  {nm}@{thr:<5} {r:3d} / {w:3d}  정밀도 {r / max(1, r + w) * 100:5.1f}%  덮음 {cov * 100:5.1f}%")
