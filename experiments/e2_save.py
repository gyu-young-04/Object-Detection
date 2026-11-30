# -*- coding: utf-8 -*-
# E2 채점 저장과 정밀도 계산: 조각내기로 새로 생긴 박스 60건(무작위 표본)을 채점 모음 이미지(outputs/e2_review)를 보고 판정한 결과.
#   OP = 맞음, A = 애매, X = 틀림. 채점자는 Claude(사용자 검수 전). 번호는 e2_analysis.py가 만든 index.json 순서(seed 21)와 짝이 맞는다.
import json
import math
import os
import statistics
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = [1, 2, 3, 4, 5, 12, 13, 20, 21, 25, 33, 35, 39, 44, 56, 59, 60]
A = [7, 8, 9, 17, 18, 28, 29, 31, 34, 37, 41, 43, 48, 53, 54, 58]
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


idx = json.load(open(os.path.join(ROOT, "outputs", "e2_review", "index.json"), encoding="utf-8"))
boxes = idx["boxes"]
labels = {}
for b in boxes:
    labels[str(b["id"])] = {"v": "OP" if b["id"] in OP else "A" if b["id"] in A else "X", "photo": b["photo"], "category": b["category"], "score": b["score"], "box": b["box"]}
out = os.path.join(ROOT, "docs", "eval", "precision_labels_e2.json")
json.dump({"note": "E2 조각내기로 새로 생긴 박스 중 무작위 60건(전체 %d건) 채점. Claude 채점, 사용자 검수 전." % idx["new_total"], "labels": labels}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

n = len(boxes)
c = Counter(v["v"] for v in labels.values())
lo, hi = wilson(c["OP"], n)
print(f"새 박스 표본 {n}건: 맞음 {c['OP']}, 애매 {c['A']}, 틀림 {c['X']}")
print(f"  엄격 정밀도(맞음/전체) {c['OP'] / n * 100:.1f}% (95% 구간 {lo * 100:.0f}~{hi * 100:.0f}%), 맞음+애매 {(c['OP'] + c['A']) / n * 100:.1f}%")

by = defaultdict(Counter)
for v in labels.values():
    by[KO[v["category"]]][v["v"]] += 1
for k, cc in by.items():
    t = sum(cc.values())
    print(f"  {k}: {t}건 중 맞음 {cc['OP']}, 애매 {cc['A']}, 틀림 {cc['X']}")
for a, b in [(0.30, 0.35), (0.35, 0.40), (0.40, 9)]:
    sub = [v for v in labels.values() if a <= v["score"] < b]
    if sub:
        k = sum(v["v"] == "OP" for v in sub)
        print(f"  점수 {a:.2f}~{min(b, 1):.2f}: {len(sub)}건 중 맞음 {k} ({k / len(sub) * 100:.0f}%)")

# 전체 새 박스 157건으로 환산: 표본 비율 x 전체
tot = idx["new_total"]
est_op = c["OP"] / n * tot
print(f"\n전체 새 박스 {tot}건 환산: 맞음 약 {est_op:.0f}건 (구간 {lo * tot:.0f}~{hi * tot:.0f}건)")
