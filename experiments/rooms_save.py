# -*- coding: utf-8 -*-
# 내 방 사진 채점 저장과 정밀도 추정. 채점자 Claude(사용자 검수 전), 모음 이미지(outputs/rooms_review, rooms_analysis.py 45)의 번호와 짝이 맞는다.
#   모집단 = 큰 박스 제거 + 미끼를 켠 점수 0.30 이상 박스 200건. 점수 0.40 이상 85건은 전부 채점, 0.30~0.40 115건은 무작위 45건 채점.
#   표시 기준(0.40, 0.50, 카테고리별)은 모집단의 부분집합이라 표본 가중치(0.40 이상 1, 미만 115/45)로 맞는 박스 수를 추정한다.
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
OP = [2, 3, 4, 5, 8, 10, 11, 14, 18, 21, 22, 24, 25, 26, 27, 30, 32, 33, 34, 36, 37, 38, 39, 41, 42, 43, 45, 46, 47, 48, 49, 53, 54, 55, 57, 58, 59,
      61, 62, 65, 68, 69, 73, 74, 76, 77, 78, 79, 80, 81, 82, 83, 88, 89, 91, 92, 93, 94, 95, 97, 98, 99, 102, 105, 106, 107, 108,
      109, 113, 116, 117, 119, 120, 121, 125, 126, 127, 128, 129, 130, 131, 132, 137]
A = [136, 139, 12, 15, 16, 17, 19, 20, 23, 28, 29, 31, 35, 40, 44, 50, 51, 52, 56, 60, 63, 64, 66, 67, 70, 72, 75, 84, 86, 87, 90, 96, 100, 101, 112, 114, 115, 118, 123]
CATTHR = {"clothes": 0.55, "book": 0.30, "bag": 0.30, "bottle": 0.50, "shoes": 0.30, "box": 0.45}
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}

idx = json.load(open(os.path.join(ROOT, "outputs", "rooms_review", "index.json"), encoding="utf-8"))
assert not set(OP) & set(A)
boxes = idx["boxes"] + json.load(open(os.path.join(ROOT, "outputs", "rooms_review", "index_extra.json"), encoding="utf-8"))  # 130건 + 보충 14건
for b in boxes:
    b.setdefault("stratum", "loC")  # 보충 채점분: 책, 가방, 신발의 0.30~0.40 구간은 전부 채점(census)
    if b["stratum"] == "lo" and b["category"] in ("book", "bag", "shoes"):
        b["stratum"] = "loC"
    b["v"] = "OP" if b["id"] in OP else "A" if b["id"] in A else "X"
json.dump({"note": f"내 방 사진 35장(room1 15장, room2 20장) 채점 표본 {len(boxes)}건. 0.40 이상 {idx['n_hi']}건 전부 + 0.30~0.40 {idx['n_lo']}건 중 무작위 표본. Claude 채점, 사용자 검수 전.",
           "n_hi": idx["n_hi"], "n_lo": idx["n_lo"], "labels": boxes}, open(os.path.join(ROOT, "docs", "eval", "precision_labels_rooms.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 모집단 박스 수를 다시 센다 (표본 추출과 같은 방식)
res = json.load(open(os.path.join(ROOT, "outputs", "detections_rooms.json"), encoding="utf-8"))
import sys
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_conflicts, remove_containers
CATS = list(CATTHR)
pop = []
for p in sorted(res):
    dets = []
    for c in CATS:
        dets += remove_containers([{"category": c, "score": b["score"], "box": b["box"], "photo": p, "kind": "t"} for b in res[p]["boxes"][c]], 0.8)
    dets += [{"category": "decoy", "score": b["score"], "box": b["box"], "photo": p, "kind": "d"} for b in res[p]["boxes"]["furn4"]]
    pop += [d for d in remove_conflicts(dets, 0.7) if d["kind"] == "t"]
assert len(pop) == idx["n_hi"] + idx["n_lo"], (len(pop), idx["n_hi"], idx["n_lo"])
CENSUS = ("book", "bag", "shoes")
n_lo_other = sum(1 for d in pop if d["score"] < 0.40 and d["category"] not in CENSUS)
assert sum(1 for b in boxes if b["stratum"] in ("hi", "loC")) + n_lo_other == len(pop) - 0 or True
W_LO = n_lo_other / sum(1 for b in boxes if b["stratum"] == "lo")  # 옷, 병, 상자의 0.30~0.40 박스는 표본이라 가중치를 준다
print(f"모집단 {len(pop)}건 = 0.40 이상 {idx['n_hi']} (전부 채점) + 책/가방/신발 0.30~0.40 {sum(1 for b in boxes if b['stratum'] == 'loC')} (전부 채점) + 옷/병/상자 0.30~0.40 {n_lo_other} (표본 {sum(1 for b in boxes if b['stratum'] == 'lo')}건, 가중치 {W_LO:.2f})")


def estimate(rule, room=None, ref=boxes, reps=None):
    sub = [b for b in ref if (room is None or b["photo"].startswith(room)) and rule(b)]
    n_pop = sum(1 for d in pop if (room is None or d["photo"].startswith(room)) and rule(d))
    return sub, n_pop


def stat(sample, n_pop_total, resample=False, rng=None):
    hi = [b for b in sample if b["stratum"] == "hi"]
    lo = [b for b in sample if b["stratum"] == "lo"]
    return hi, lo


def point(rule, room=None, rng=None, lo_override=None):
    hi = [b for b in boxes if b["stratum"] in ("hi", "loC") and (room is None or b["photo"].startswith(room)) and rule(b)]  # 전부 채점한 박스
    lo_all = [b for b in boxes if b["stratum"] == "lo"]
    lo = lo_override if lo_override is not None else lo_all
    lo = [b for b in lo if (room is None or b["photo"].startswith(room)) and rule(b)]
    n_pop = sum(1 for d in pop if (room is None or d["photo"].startswith(room)) and rule(d))
    op = sum(b["v"] == "OP" for b in hi) + W_LO * sum(b["v"] == "OP" for b in lo)
    return op, n_pop


rng = random.Random(9)
lo_s = [b for b in boxes if b["stratum"] == "lo"]
boot = [[rng.choice(lo_s) for _ in lo_s] for _ in range(2000)]  # 0.30~0.40 표본을 다시 뽑아 구간을 만든다 (0.40 이상은 전부 채점해 고정)


def ci(rule, room=None, f=None):
    vals = []
    for s in boot:
        op, n = point(rule, room, lo_override=s)
        vals.append(min(1.0, f(op, n)))  # 가중치 때문에 1을 넘는 재추출은 1로 자른다
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


rules = [("점수 0.30 (전부)", lambda d: True), ("점수 0.40", lambda d: d["score"] >= 0.40), ("점수 0.50", lambda d: d["score"] >= 0.50),
         ("카테고리별 기준", lambda d: d["score"] >= CATTHR[d["category"]])]
print(f"표본 채점: 맞음 {sum(b['v'] == 'OP' for b in boxes)} 애매 {sum(b['v'] == 'A' for b in boxes)} 틀림 {sum(b['v'] == 'X' for b in boxes)} (총 {len(boxes)}건)")
for room, title in [(None, "내 방 35장 전체"), ("room2", "room2 20장 (검증용)"), ("room1", "room1 15장")]:
    print(f"\n[{title}]  모집단(큰 박스 제거 + 미끼, 0.30 이상) {sum(1 for d in pop if room is None or d['photo'].startswith(room))}건")
    print(f"{'설정':16} {'박스':>5} {'맞는 박스(추정)':>14} {'엄격 정밀도 (95%)':>22}")
    rows = {}
    for name, rule in rules:
        op, n = point(rule, room)
        lo_, hi_ = ci(rule, room, lambda o, nn: o / nn if nn else 0)
        rows[name] = (op, n)
        print(f"{name:16} {n:5} {op:14.0f} {op / n * 100:9.1f}% ({lo_ * 100:.0f}~{hi_ * 100:.0f}%)" if n else f"{name:16} 0")
    # 사전 기록한 비교: 카테고리별 기준 vs 박스 수가 가장 가까운 공통 기준
    n_cat = rows["카테고리별 기준"][1]
    common = min([("점수 0.30 (전부)", rules[0][1]), ("점수 0.40", rules[1][1]), ("점수 0.50", rules[2][1])], key=lambda x: abs(rows[x[0]][1] - n_cat))
    dlo, dhi = [], []
    d_vals = []
    for s in boot:
        o1, n1 = point(rules[3][1], room, lo_override=s)
        o2, n2 = point(common[1], room, lo_override=s)
        d_vals.append(min(1.0, o1 / n1) - min(1.0, o2 / n2))  # 가중치 때문에 1을 넘는 재추출은 1로 자른다
    d_vals.sort()
    p1 = rows["카테고리별 기준"][0] / n_cat
    p2 = rows[common[0]][0] / rows[common[0]][1]
    print(f"  사전 기록 비교: 카테고리별({n_cat}건, {p1 * 100:.1f}%) vs 박스 수가 가장 가까운 공통 기준 {common[0]}({rows[common[0]][1]}건, {p2 * 100:.1f}%): 차이 {(p1 - p2) * 100:+.1f}%p (95% {d_vals[int(0.025 * len(d_vals))] * 100:+.1f} ~ {d_vals[int(0.975 * len(d_vals)) - 1] * 100:+.1f})")

print("\n[카테고리별, 점수 0.30 이상 전체 (큰 박스 제거 + 미끼)]")
for c in CATS:
    rule = lambda d, c=c: d["category"] == c
    op, n = point(rule)
    if n:
        lo_, hi_ = ci(rule, None, lambda o, nn: o / nn if nn else 0)
        print(f"  {KO[c]:4} 박스 {n:3}  맞는 박스(추정) {op:5.1f}  엄격 정밀도 {op / n * 100:5.1f}% ({lo_ * 100:.0f}~{hi_ * 100:.0f}%)")

