# -*- coding: utf-8 -*-
# 설정별 기여도 분석(절제 분석): 후처리·표시 설정을 켜고 끄며 정밀도와 맞는 박스 수가 어떻게 달라지는지 계산한다. 모델 없이 저장된 채점·탐지 결과만 쓴다.
#   요인: N = 큰 박스 제거(remove_containers), D = 미끼 묶음(furn4: 질의 1번 추가), T = 표시 점수 기준(0.30 / 0.40 / 0.50 / 카테고리별 규칙)
#   기준(N=0, D=0, T=0.30) = 채점한 306건. 사진 단위 부트스트랩으로 "기준과의 차이"의 95% 구간을 같이 낸다.
import json
import math
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_conflicts, remove_containers

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
CATS = ["clothes", "book", "bag", "bottle", "shoes", "box"]
GRID = [round(0.30 + 0.05 * i, 2) for i in range(9)]
TARGET, MIN_N = 0.60, 5  # 카테고리별 규칙(사전 기록): 점수 t 이상 박스의 엄격 정밀도 60% 이상, 5건 이상인 가장 낮은 t

e1d = json.load(open(os.path.join(ROOT, "outputs", "detections_e1d.json"), encoding="utf-8"))
base = {}  # 사진 -> 채점된 박스
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        if name in CONTROL or name not in e1d:
            continue
        base[name] = [{"category": d["category"], "score": d["score"], "box": d["box"], "v": "OP" if lab[name][str(i)]["v"] in "OP" else lab[name][str(i)]["v"]}
                      for i, d in enumerate(r["detections"], 1)]
photos = sorted(base)
rows_all = [b for ts in base.values() for b in ts]
print(f"사진 {len(photos)}장, 채점 박스 {len(rows_all)}건 {dict(Counter(b['v'] for b in rows_all))}")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# 카테고리별 기준: 규칙을 40장 전체에 적용 (cat_thresholds.py와 같은 규칙)
catthr = {}
for cat in CATS:
    catthr[cat] = None
    for t in GRID:
        sub = [b for b in rows_all if b["category"] == cat and b["score"] >= t]
        if len(sub) >= MIN_N and sum(b["v"] == "OP" for b in sub) / len(sub) >= TARGET:
            catthr[cat] = t
            break
print("카테고리별 기준(규칙):", catthr)


def apply(photo, N, D, T):
    dets = [dict(b, kind="old") for b in base[photo]]
    if D:
        dets += [{"category": "decoy", "score": b["score"], "box": b["box"], "kind": "new"} for b in e1d[photo]["boxes"]["furn4"]]
    out = remove_conflicts(dets, 0.7)
    out = [d for d in out if d["kind"] == "old"]
    if N:
        out = remove_containers(out)
    if T == "cat":
        out = [d for d in out if catthr[d["category"]] is not None and d["score"] >= catthr[d["category"]]]
    else:
        out = [d for d in out if d["score"] >= T]
    return out


def counts(selected):
    c = Counter(b["v"] for b in selected)
    return len(selected), c["OP"], c["A"], c["X"]


CONFIGS = [(N, D, T) for T in (0.30, 0.40, 0.50, "cat") for D in (0, 1) for N in (0, 1)]


def name_of(cfg):
    N, D, T = cfg
    return f"{'N' if N else '-'}{'D' if D else '-'} {('카테고리별' if T == 'cat' else format(T, '.2f'))}"


cache = {cfg: {p: counts(apply(p, *cfg)) for p in photos} for cfg in CONFIGS}


def total(cfg, ps=None):
    ps = ps or photos
    n = op = a = x = 0
    for p in ps:
        c = cache[cfg][p]
        n, op, a, x = n + c[0], op + c[1], a + c[2], x + c[3]
    return n, op, a, x


def prec(cfg, ps):
    n, op, a, x = total(cfg, ps)
    return op / n if n else 0.0


REF = (0, 0, 0.30)
rng = random.Random(7)
boot = [[rng.choice(photos) for _ in photos] for _ in range(2000)]


def diff_ci(cfg, f):
    vals = sorted(f(cfg, s) - f(REF, s) for s in boot)
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


queries = lambda cfg: 6 + cfg[1]
op0 = total(REF)[1]
print(f"\n[전체 조합] 기준 {name_of(REF)}: 박스 {total(REF)[0]}, 맞음 {op0}, 정밀도 {op0 / total(REF)[0] * 100:.1f}%")
print(f"{'설정':14} {'박스':>5} {'맞음':>5} {'애매':>5} {'틀림':>5} {'엄격 정밀도(95%)':>20} {'맞음 확보':>8} {'기준 대비 정밀도 차(사진 부트스트랩 95%)':>34} {'질의':>4} {'파레토':>6}")
results = {}
for cfg in CONFIGS:
    n, op, a, x = total(cfg)
    lo, hi = wilson(op, n)
    results[cfg] = (n, op, op / n if n else 0, queries(cfg))
for cfg in CONFIGS:
    n, op, a, x = total(cfg)
    lo, hi = wilson(op, n)
    dlo, dhi = diff_ci(cfg, prec)
    dominated = any(o != cfg and results[o][2] >= results[cfg][2] and results[o][1] >= results[cfg][1] and results[o][3] <= results[cfg][3]
                    and (results[o][2] > results[cfg][2] or results[o][1] > results[cfg][1] or results[o][3] < results[cfg][3]) for o in CONFIGS)
    print(f"{name_of(cfg):14} {n:5} {op:5} {a:5} {x:5} {op / n * 100:7.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f}%) {op / op0 * 100:7.0f}% {(op / n - op0 / total(REF)[0]) * 100:+8.1f}%p ({dlo * 100:+.1f} ~ {dhi * 100:+.1f}) {queries(cfg):6} {'' if dominated else '  *':>6}")

print("\n[요인 하나씩 켤 때 효과: 기준 대비, 다른 요인은 끈 채] (N, D, T=0.30)")
for cfg, title in [((1, 0, 0.30), "큰 박스 제거(N)"), ((0, 1, 0.30), "미끼 묶음(D)"), ((0, 0, 0.40), "점수 0.40"), ((0, 0, 0.50), "점수 0.50"), ((0, 0, "cat"), "카테고리별 기준")]:
    n, op, a, x = total(cfg)
    dlo, dhi = diff_ci(cfg, prec)
    lo_op, hi_op = diff_ci(cfg, lambda c, s: sum(cache[c][p][1] for p in s))
    print(f"  {title:14} 박스 {n - total(REF)[0]:+4}, 맞음 {op - op0:+4} (95% {lo_op:+.0f}~{hi_op:+.0f}), 정밀도 {(op / n - op0 / total(REF)[0]) * 100:+5.1f}%p (95% {dlo * 100:+.1f}~{dhi * 100:+.1f})")

print("\n[전부 켠 설정에서 하나씩 끌 때] (전부 = N + D + 점수 0.40 / 카테고리별)")
for T in (0.40, "cat"):
    full = (1, 1, T)
    nf, opf, _, _ = total(full)
    print(f"  전부 = {name_of(full)}: 박스 {nf}, 맞음 {opf}, 정밀도 {opf / nf * 100:.1f}%")
    for off, cfg in [("N 끔", (0, 1, T)), ("D 끔", (1, 0, T)), ("T=0.30으로", (1, 1, 0.30))]:
        n, op, a, x = total(cfg)
        print(f"     {off:10} 박스 {n:4}, 맞음 {op:4} ({op - opf:+d}), 정밀도 {op / n * 100:5.1f}% ({(op / n - opf / nf) * 100:+.1f}%p)")

json.dump({name_of(c): {"boxes": results[c][0], "correct": results[c][1], "precision": round(results[c][2], 4), "queries": results[c][3]} for c in CONFIGS},
          open(os.path.join(ROOT, "outputs", "ablation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
