# -*- coding: utf-8 -*-
# 채점자 일치도: 사용자 판정(data/feedback.json)과 Claude 채점이 얼마나 같은가 (Cohen의 카파, 사진 단위 부트스트랩 구간).
#   사용자 판정 O/P(맞음 계열), X(틀림) 대 Claude OP / A(애매) / X. 애매는 사용자 쪽에 없는 범주라 세 가지 방식으로 본다:
#   (1) 애매 제외, (2) 애매를 틀림으로(엄격), (3) 애매를 맞음으로(관대)
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import iou

fb = json.load(open(os.path.join(ROOT, "data", "feedback.json"), encoding="utf-8"))
E = os.path.join(ROOT, "docs", "eval")
ai = {}
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        for i, d in enumerate(r["detections"], 1):
            v = lab[name][str(i)]["v"]
            ai.setdefault(name, []).append((d["box"], d["category"], "OP" if v in "OP" else v))

pairs = []  # (사진, 사용자 판정 맞음?, Claude 판정)
skipped = Counter()
for r in fb:
    if r["verdict"] not in ("O", "P", "X"):
        skipped[r["verdict"]] += 1
        continue
    m = next((v for box, cat, v in ai.get(r["photo"], []) if iou(box, r["box"]) > 0.9 and cat == r["category"]), None)
    if m is None:
        skipped["짝 없음"] += 1
        continue
    pairs.append((r["photo"], r["verdict"] in "OP", m))
print(f"짝이 맞은 박스 {len(pairs)}건, 제외 {dict(skipped)}")
c = Counter((u, m) for _, u, m in pairs)
print("(사용자 맞음 / 틀림) x (Claude 맞음 / 애매 / 틀림)")
for u in (True, False):
    print(f"  사용자 {'맞음' if u else '틀림'}: Claude 맞음 {c[(u, 'OP')]:3}  애매 {c[(u, 'A')]:3}  틀림 {c[(u, 'X')]:3}")


def kappa(items):
    """items: [(사용자 맞음?, Claude 맞음?)] -> (일치율, 카파)"""
    n = len(items)
    if n == 0:
        return float("nan"), float("nan")
    po = sum(1 for u, m in items if u == m) / n
    pu = sum(1 for u, _ in items if u) / n
    pm = sum(1 for _, m in items if m) / n
    pe = pu * pm + (1 - pu) * (1 - pm)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def prep(mode):
    if mode == "제외":
        return [(u, m == "OP") for _, u, m in pairs if m != "A"]
    return [(u, m == "OP" or (mode == "관대" and m == "A")) for _, u, m in pairs]


photos = sorted({p for p, _, _ in pairs})
by_photo = {p: [x for x in pairs if x[0] == p] for p in photos}
rng = random.Random(11)
print(f"\n{'방식':8} {'건수':>5} {'일치율':>7} {'카파':>6}  카파 95% 구간(사진 부트스트랩)")
for mode in ("제외", "엄격", "관대"):
    items = prep(mode)
    po, k = kappa(items)
    ks = []
    for _ in range(2000):
        sample = [x for p in (rng.choice(photos) for _ in photos) for x in by_photo[p]]
        it = [(u, (m == "OP") or (mode == "관대" and m == "A")) for _, u, m in sample if not (mode == "제외" and m == "A")]
        kk = kappa(it)[1]
        if kk == kk:
            ks.append(kk)
    ks.sort()
    print(f"{mode:8} {len(items):5} {po * 100:6.1f}% {k:6.2f}  ({ks[int(0.025 * len(ks))]:.2f} ~ {ks[int(0.975 * len(ks)) - 1]:.2f})")
print("\n해석 기준(Landis & Koch): 0.41~0.60 보통, 0.61~0.80 상당한 일치, 0.81 이상 거의 완전한 일치")
