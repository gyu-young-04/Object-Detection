# -*- coding: utf-8 -*-
# 웹 사진 40장에서 OWLv2 large와 OmDet-Turbo가 새로 낸(기존 채점에 없던) 박스 276건의 채점을 저장한다. 채점자 Claude(사용자 검수 전).
#   번호는 outputs/web_models_review/index.json(web_models_analysis.py가 만든다)과 짝이 맞는다. 번호 순서: 가방 1~56, 책 57~227, 옷 228~276.
#   OP = 맞음(그 카테고리 이름으로 맞는 물건), A = 애매, 나머지 = 틀림. 책은 기본이 맞음이고 예외(애매/틀림)만 적었다.
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 가방: 비닐봉지는 가방으로 센다(내 방 채점과 같은 기준). 바구니, 상자, 쿠션은 틀림.
BAG_OP = [30, 31, 36, 50]
BAG_A = [1, 7, 20, 25, 35, 42, 49, 53]
# 책: 어두워서 책인지 확실하지 않은 박스, 잡지/소책자 더미, 서류철(바인더)은 애매
BOOK_A = [58, 68, 70, 71, 72, 73, 74, 75, 76, 82, 87, 92, 98, 99, 143, 156, 163, 165, 179, 181, 183, 184, 188, 190, 192, 193, 195, 196, 197, 203, 204, 208, 214]
BOOK_X = [57, 77, 78, 90, 168, 178, 191, 201, 205, 206, 207, 209, 220, 226, 227]
# 옷: 침구(이불, 베개)는 틀림, 수건과 어두운 천은 애매
CLOTH_OP = [237, 238, 239] + list(range(241, 249)) + [259, 260, 266, 267, 275, 276]
CLOTH_A = [230, 235, 236, 240, 249, 251, 263, 265, 268, 272, 273, 274]

items = json.load(open(os.path.join(ROOT, "outputs", "web_models_review", "index.json"), encoding="utf-8"))
assert len(items) == 276, len(items)
OP, A = set(BAG_OP) | set(CLOTH_OP), set(BAG_A) | set(BOOK_A) | set(CLOTH_A)
for i in range(57, 228):
    if i not in BOOK_A and i not in BOOK_X:
        OP.add(i)
assert not OP & A
for d in items:
    d["v"] = "OP" if d["id"] in OP else "A" if d["id"] in A else "X"
json.dump({"note": "웹 사진 40장에서 OWLv2 large와 OmDet-Turbo가 새로 낸 박스 276건 채점. Claude 채점, 사용자 검수 전. OP는 그 카테고리 이름으로 맞는 물건.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_web_models.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", dict(Counter(d["v"] for d in items)))
for cat in ("bag", "book", "clothes"):
    print(cat, dict(Counter(d["v"] for d in items if d["category"] == cat)))
