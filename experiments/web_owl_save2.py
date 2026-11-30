# -*- coding: utf-8 -*-
# OWLv2 웹 사진 확인(병/신발/상자)에서 새로 나온 박스 101건의 채점을 저장한다. 채점자 Claude(사용자 검수 전), 번호는 outputs/web_owl_review2/index.json과 짝이 맞는다.
#   OP = 맞음, A = 애매, 나머지 = 틀림.
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = [2, 3, 5, 6, 8, 14, 15, 16, 18,  # 병
      25, 32, 33, 34, 35, 38, 42, 43, 44, 48, 50, 52, 53, 54, 56, 57, 58, 59, 60, 61, 62, 64, 65, 70, 72, 73, 81, 84, 87, 91,  # 상자
      98, 100, 101]  # 신발
A = [4, 7, 10, 11, 17, 19, 20, 21, 26, 28, 29, 39, 40, 46, 47, 51, 63, 66, 71, 77, 82, 92, 96, 97, 99]
items = json.load(open(os.path.join(ROOT, "outputs", "web_owl_review2", "index.json"), encoding="utf-8"))
assert not set(OP) & set(A)
assert len(items) == 101, len(items)
for d in items:
    d["v"] = "OP" if d["id"] in OP else "A" if d["id"] in A else "X"
json.dump({"note": "OWLv2 웹 사진 확인(병/신발/상자)에서 새로 나온 박스 101건 채점. Claude 채점, 사용자 검수 전.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_web_owl2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", dict(Counter(d["v"] for d in items)))
