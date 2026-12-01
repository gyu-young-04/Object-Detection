# -*- coding: utf-8 -*-
# OWLv2 이름 변형 채점: outputs/detections_owlv2_names.json의 이름마다, 점수 기준 0.10/0.15/0.20/0.30에서 영역 채점(맞음/틀림, 정밀도, 덮은 비율)을 낸다.
#   사용: python experiments\owl_names_eval.py
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recall_analysis as ra  # noqa: E402
import recall_eval as ev  # noqa: E402

NAMES = {
    "clothes": ["clothes", "jacket", "coat", "sweater", "shirt", "pants", "hoodie", "clothing", "a pile of clothes"],
    "book": ["book", "books", "notebook", "textbook", "magazine", "book on a shelf"],
    "bag": ["bag", "handbag", "tote bag", "backpack", "purse", "shopping bag", "paper bag"],
}
REST = "rest" in sys.argv[1:]  # python owl_names_eval.py rest -> 나머지 23장(12장에서 고른 이름의 새 사진 검증)
if REST:
    from regions_rest import REGIONS_REST
    for c in ev.REGIONS:
        ev.REGIONS[c].update(REGIONS_REST[c])
data = json.load(open(os.path.join(ra.ROOT, "outputs", "detections_owlv2_names_rest.json" if REST else "detections_owlv2_names.json"), encoding="utf-8"))
for cat, names in NAMES.items():
    print(f"\n[{cat}] OWLv2 이름별 (점수 기준 0.10 / 0.20 / 0.30: 맞음/틀림, 덮은 비율)")
    rows = []
    for nm in names:
        cells = []
        for thr in (0.10, 0.20, 0.30):
            ra.res.clear()
            ra.res.update(data)
            r, w, cov = ev.evaluate(cat, f"{nm}@{thr}")
            cells.append((r, w, cov))
        rows.append((nm, cells))
        print(f"  {nm:18}" + "".join(f"  {r:3d}/{w:3d} ({cov * 100:3.0f}%)" for r, w, cov in cells))
