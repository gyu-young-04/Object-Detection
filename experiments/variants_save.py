# -*- coding: utf-8 -*-
# 변형 시험에서 새로 나온(기존 채점에 없던) 박스 170건의 채점을 저장한다. 채점자 Claude(사용자 검수 전), 번호는 outputs/variants_review/index.json과 짝이 맞는다.
#   OP = 맞음, A = 애매, 나머지 = 틀림. 카테고리 이름이 달라도 그 카테고리(옷/책/가방/병/신발/상자)로 맞는 물건인지로 판정했다.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = [12, 13, 21, 31, 43, 45, 47, 48, 49, 54, 55, 56, 57, 58, 59, 60, 61, 78, 85, 100, 121, 123, 124, 128, 132, 136, 142, 147, 148, 150, 155]
A = [5, 17, 26, 36, 39, 40, 41, 44, 51, 63, 64, 66, 72, 77, 80, 81, 82, 87, 99, 101, 102, 106, 120, 126, 127, 129, 130, 133, 137, 139, 140, 144]
items = json.load(open(os.path.join(ROOT, "outputs", "variants_review", "index.json"), encoding="utf-8"))
assert not set(OP) & set(A)
assert len(items) == 170, len(items)
for d in items:
    d["v"] = "OP" if d["id"] in OP else "A" if d["id"] in A else "X"
json.dump({"note": "카테고리 이름 변형 실험에서 새로 나온 박스 170건 채점. Claude 채점, 사용자 검수 전. OP는 그 카테고리 이름으로 맞는 물건.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_variants.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
from collections import Counter
print("저장:", dict(Counter(d["v"] for d in items)))
