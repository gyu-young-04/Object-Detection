# -*- coding: utf-8 -*-
# web_models_save.py 다음에 추가한 100건(OWLv2 base 점수 0.20 기준을 비교에 넣으면서 새로 생긴 박스)의 채점을 저장한다. 채점자 Claude(사용자 검수 전).
#   번호는 그때의 outputs/web_models_review/index.json과 짝이 맞는다(web_models_analysis.py를 다시 돌리면 이 폴더가 새로 만들어지므로 저장 파일 docs/eval/precision_labels_web_models2.json이 기록이다).
#   번호 순서: 가방 1~3, 책 4~98, 옷 99~100. OP = 맞음, A = 애매, 나머지 = 틀림. 책은 기본이 맞음이고 예외만 적었다.
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = [2, 25, 51, 57, 58, 59, 60, 61, 62, 63, 64, 71, 74, 75, 81, 83, 93]
X = [1, 3, 50, 56, 65, 66, 67, 68, 69, 70, 72, 73, 88, 94, 99]
OP_FORCE = [100]
items = json.load(open(os.path.join(ROOT, "outputs", "web_models_review", "index.json"), encoding="utf-8"))
assert len(items) == 100, len(items)
for d in items:
    i = d["id"]
    d["v"] = "A" if i in A else "X" if i in X else "OP"
assert not set(A) & set(X)
json.dump({"note": "웹 사진 40장, OWLv2 base 점수 0.20 기준에서 새로 생긴 박스 100건 채점. Claude 채점, 사용자 검수 전.", "labels": items},
          open(os.path.join(ROOT, "docs", "eval", "precision_labels_web_models2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("저장:", dict(Counter(d["v"] for d in items)))
for cat in ("bag", "book", "clothes"):
    print(cat, dict(Counter(d["v"] for d in items if d["category"] == cat)))
