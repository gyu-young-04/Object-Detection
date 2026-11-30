# -*- coding: utf-8 -*-
# OWLv2 웹 사진 확인에서 새로 나온(기존 채점에 없던) 박스 117건의 채점을 저장한다. 채점자 Claude(사용자 검수 전), 번호는 outputs/web_owl_review/index.json과 짝이 맞는다.
#   OP = 맞음(그 카테고리 이름으로 맞는 물건), A = 애매, 나머지 = 틀림.
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = ([5, 8, 9, 10] + list(range(14, 25)) + list(range(25, 37)) + [37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48] + list(range(49, 57)) + [65, 66, 67, 68, 69, 70]
      + [79, 80, 81, 82, 83, 84] + [85, 86, 92, 93, 94, 95, 96] + [98, 99, 100, 101, 102, 103, 106, 107, 108] + list(range(109, 118)))
A = [2, 3, 4, 12, 45, 58, 64, 72, 74, 87, 89, 90, 104, 105]
items = json.load(open(os.path.join(ROOT, "outputs", "web_owl_review", "index.json"), encoding="utf-8"))
assert not set(OP) & set(A)
assert len(items) == 117, len(items)
for d in items:
    d["v"] = "OP" if d["id"] in OP else "A" if d["id"] in A else "X"
json.dump({"note": "OWLv2 웹 사진 확인에서 새로 나온 박스 117건 채점. Claude 채점, 사용자 검수 전. OP는 그 카테고리 이름으로 맞는 물건.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_web_owl.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", dict(Counter(d["v"] for d in items)))
