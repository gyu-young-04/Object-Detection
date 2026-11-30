# -*- coding: utf-8 -*-
# 웹 사진 확인 시험에서 새로 나온(기존 채점에 없던) 박스 197건의 채점을 저장한다. 채점자 Claude(사용자 검수 전), 번호는 outputs/web_recall_review/index.json과 짝이 맞는다.
#   OP = 맞음(그 카테고리 이름으로 맞는 물건), A = 애매, 나머지 = 틀림. 번호가 1~197 전부 있어야 한다.
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = [13, 15, 16, 20, 23, 26, 27, 28, 35, 36, 38, 39, 40, 41, 42, 43, 45, 46, 47, 49, 50, 51, 52, 53, 54, 58, 59, 60, 61, 62, 63, 65, 66, 72, 82, 95, 96, 106, 107, 129,
      133, 134, 151, 152, 153, 154, 155, 159, 160, 161, 163, 164, 173, 189, 191, 192, 195, 196, 197]
A = [4, 9, 11, 14, 21, 24, 25, 29, 44, 48, 64, 69, 73, 77, 80, 84, 97, 105, 110, 114, 126, 130,
     131, 132, 135, 137, 138, 140, 141, 142, 146, 169, 170, 172, 176, 179, 183, 185, 186, 190]
items = json.load(open(os.path.join(ROOT, "outputs", "web_recall_review", "index.json"), encoding="utf-8"))
assert not set(OP) & set(A)
assert len(items) == 197, len(items)
for d in items:
    d["v"] = "OP" if d["id"] in OP else "A" if d["id"] in A else "X"
json.dump({"note": "재현율 개선 시험의 웹 사진 확인에서 새로 나온 박스 197건 채점. Claude 채점, 사용자 검수 전. OP는 그 카테고리 이름으로 맞는 물건.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_web_recall.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", dict(Counter(d["v"] for d in items)))
