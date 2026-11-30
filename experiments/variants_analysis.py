# -*- coding: utf-8 -*-
# 변형 시험 분석: (A) text_threshold를 바꿨을 때, (B) 카테고리 이름 표현을 바꿨을 때 최종 박스(충돌 규칙 후)의 개수와 정밀도.
#   방식: 시나리오마다 6개 카테고리 박스를 합쳐 충돌 규칙(겹침 0.7)을 적용하고, 각 박스를 기존 채점(채점 306건 + 이번 변형 채점)과
#   "같은 카테고리, 겹침 0.5 초과"로 짝지어 판정을 붙인다. 짝이 없는 박스는 "채점 안 됨"으로 세고, 모음 이미지를 만든다(sheet).
#   사용: python variants_analysis.py            -> 표 출력 + 채점 안 된 박스 모음 이미지(outputs/variants_review)
#         variants_save.py가 docs/eval/precision_labels_variants.json을 만들면 다시 실행해 정밀도를 완성한다.
import json
import math
import os
import random
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import iou, remove_conflicts

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
CATS = ["clothes", "book", "bag", "bottle", "shoes", "box"]
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}
TEXT_THRS = ["0.1", "0.15", "0.25", "0.35", "0.45"]
var = json.load(open(os.path.join(ROOT, "outputs", "detections_variants.json"), encoding="utf-8"))
photos = sorted(var)
print(f"변형 결과가 있는 사진 {len(photos)}장")

pool = []  # 채점된 박스: {photo, category, box, v}
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        if name in CONTROL:
            continue
        for i, d in enumerate(r["detections"], 1):
            pool.append({"photo": name, "category": d["category"], "box": d["box"], "v": "OP" if lab[name][str(i)]["v"] in "OP" else lab[name][str(i)]["v"]})
extra_path = os.path.join(E, "precision_labels_variants.json")
n_extra = 0
if os.path.exists(extra_path):
    extra = json.load(open(extra_path, encoding="utf-8"))["labels"]
    pool += [{"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]} for x in extra]
    n_extra = len(extra)
# 이전 실험에서 채점한 박스도 풀에 넣는다(base 모델에서만 나온 새 박스 71건, garment로 새로 잡힌 옷 박스 24건)
for x in json.load(open(os.path.join(E, "precision_labels_base_new71.json"), encoding="utf-8"))["boxes"]:
    pool.append({"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]})
for ph, rows in json.load(open(os.path.join(E, "precision_labels_garment_new24.json"), encoding="utf-8"))["labels"].items():
    for x in rows.values():
        pool.append({"photo": ph, "category": "clothes", "box": x["box"], "v": "OP" if x["v"] in "OP" else x["v"]})
by_photo = {}
for p in pool:
    by_photo.setdefault(p["photo"], []).append(p)
print(f"채점 풀 {len(pool)}건 (이번 변형 채점 {n_extra}건)")


def label_of(photo, cat, box):
    best = None
    for p in by_photo.get(photo, []):
        if p["category"] == cat and iou(p["box"], box) > 0.5:
            if best is None or iou(p["box"], box) > best[0]:
                best = (iou(p["box"], box), p["v"])
    return best[1] if best else None


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def scenario(per_cat_fn):
    """per_cat_fn(photo, cat) -> [{score, box}] 로 카테고리 박스를 받아 충돌 규칙 후 최종 박스에 판정을 붙인다."""
    out = []
    for ph in photos:
        dets = [{"category": c, "score": b["score"], "box": b["box"], "photo": ph} for c in CATS for b in per_cat_fn(ph, c)]
        for d in remove_conflicts(dets, 0.7):
            d["v"] = label_of(ph, d["category"], d["box"])
            out.append(d)
    return out


def summarize(title, boxes, base_stats=None):
    c = Counter(b["v"] for b in boxes)
    n_l = len(boxes) - c[None]
    lo, hi = wilson(c["OP"], n_l)
    print(f"{title:34} 박스 {len(boxes):4}  맞음 {c['OP']:3} 애매 {c['A']:3} 틀림 {c['X']:3} 채점 안 됨 {c[None]:3}"
          + (f"  엄격 정밀도(채점된 것 기준) {c['OP'] / n_l * 100:5.1f}% ({lo * 100:.0f}~{hi * 100:.0f}%)" if n_l else ""))
    return c


unlabeled = []
base_fn = lambda ph, c: var[ph]["text"][c]["0.25"]
print("\n[A] text_threshold (box_threshold 0.30, 카테고리 이름은 기본값). 0.25가 기본")
for t in TEXT_THRS:
    boxes = scenario(lambda ph, c, t=t: var[ph]["text"][c][t])
    summarize(f"text_threshold {t}", boxes)
    unlabeled += [b for b in boxes if b["v"] is None]
raw = Counter()
for ph in photos:
    for c in CATS:
        for t in TEXT_THRS:
            raw[t] += var[ph]["text"][c]["_raw"][t][1]
print("  (참고) 빈 라벨(어떤 단어와도 안 맞아 버려진 박스) 수:", {t: raw[t] for t in TEXT_THRS})

print("\n[B] 카테고리 이름 표현 (해당 카테고리만 바꾸고 나머지는 기본, text_threshold 0.25) + 이전 실험의 base 모델, garment")
variants = {}
for ph in photos:
    for v, r in var[ph]["prompt"].items():
        variants[v] = r["category"]
base_model = json.load(open(os.path.join(ROOT, "outputs", "detections_base_400.json"), encoding="utf-8"))
garment = json.load(open(os.path.join(ROOT, "outputs", "clothes_prompts.json"), encoding="utf-8"))["runs"]["garment"]
# 카테고리마다 비교할 시스템: (이름, 그 카테고리 박스를 어디서 가져오나)
systems = {}
for cat in CATS:
    systems[cat] = [(f"'{cat}' (기본)", lambda ph, c: var[ph]["text"][c]["0.25"], False)]
cat_of = variants
for v, c in variants.items():
    systems[c].append((f"'{v}'", (lambda v: lambda ph, cc: var[ph]["prompt"][v]["boxes"] if cc == cat_of[v] else var[ph]["text"][cc]["0.25"])(v), False))
for cat in CATS:  # base 모델 전체 교체(모든 카테고리를 base로)
    systems[cat].append(("base 모델 (이전 실험)", lambda ph, c: base_model[ph]["boxes"][c] if ph in base_model else [], True))
systems["clothes"].append(("'garment' (이전 실험)", lambda ph, c: garment[ph] if c == "clothes" and ph in garment else var[ph]["text"][c]["0.25"], False))

found = {cat: {} for cat in CATS}  # 카테고리별 시스템별 맞는 박스들(상대 재현율용)
for cat in CATS:
    print(f"\n  --- {KO[cat]}")
    rows = []
    for name, fn, _ in systems[cat]:
        boxes = scenario(fn)
        sub = [b for b in boxes if b["category"] == cat]
        cv = Counter(b["v"] for b in sub)
        found[cat][name] = [b for b in sub if b["v"] == "OP"]
        rows.append((name, len(sub), cv))
        unlabeled += [b for b in sub if b["v"] is None]
    # 카테고리 풀: 모든 시스템이 찾은 맞는 박스의 합집합(같은 사진, 겹침 0.5 초과는 같은 박스)
    clusters = []
    for ops in found[cat].values():
        for b in ops:
            if not any(c0["photo"] == b["photo"] and iou(c0["box"], b["box"]) > 0.5 for c0 in clusters):
                clusters.append(b)
    P = len(clusters)
    print(f"      풀(모든 시스템이 찾은 서로 다른 맞는 박스) {P}건")
    print(f"      {'이름':26} {'박스':>4} {'맞음':>4} {'애매':>4} {'틀림':>4} {'채점X':>5} {'엄격 정밀도':>10} {'상대 재현율(맞음/풀)':>18}")
    for name, n, cv in rows:
        n_l = n - cv[None]
        print(f"      {name:26} {n:4} {cv['OP']:4} {cv['A']:4} {cv['X']:4} {cv[None]:5} {(cv['OP'] / n_l * 100 if n_l else 0):9.1f}% {(cv['OP'] / P * 100 if P else 0):12.0f}%")

# 채점 안 된 박스 모음 (같은 사진, 같은 카테고리, 겹침 0.5 초과는 한 번만)
uniq = []
for b in unlabeled:
    if not any(u["photo"] == b["photo"] and u["category"] == b["category"] and iou(u["box"], b["box"]) > 0.5 for u in uniq):
        uniq.append(b)
print(f"\n채점 안 된 박스 {len(unlabeled)}건 -> 중복 정리 후 {len(uniq)}건")
if uniq:
    random.seed(5)
    uniq.sort(key=lambda d: (d["category"], d["photo"], d["box"][1]))
    for i, d in enumerate(uniq, 1):
        d["id"] = i
    out_dir = os.path.join(ROOT, "outputs", "variants_review")
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    json.dump([{k: d[k] for k in ("id", "photo", "category", "score", "box")} for d in uniq], open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 22)
    CW, CH, HEAD, COLS, ROWS = 400, 330, 30, 4, 3
    per = COLS * ROWS
    for s in range(0, len(uniq), per):
        chunk = uniq[s:s + per]
        sheet = Image.new("RGB", (COLS * CW, ROWS * CH), (245, 245, 245))
        dr = ImageDraw.Draw(sheet)
        for k, d in enumerate(chunk):
            img = Image.open(os.path.join(ROOT, "data", d["photo"])).convert("RGB")
            x1, y1, x2, y2 = d["box"]
            pw, ph_ = (x2 - x1) * 0.15 + 12, (y2 - y1) * 0.15 + 12
            cx1, cy1, cx2, cy2 = max(0, x1 - pw), max(0, y1 - ph_), min(img.width, x2 + pw), min(img.height, y2 + ph_)
            crop = img.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
            sc = min((CW - 8) / crop.width, (CH - HEAD - 8) / crop.height)
            crop = crop.resize((max(1, int(crop.width * sc)), max(1, int(crop.height * sc))))
            ImageDraw.Draw(crop).rectangle([(x1 - cx1) * sc, (y1 - cy1) * sc, (x2 - cx1) * sc, (y2 - cy1) * sc], outline=(230, 57, 70), width=3)
            ox, oy = (k % COLS) * CW, (k // COLS) * CH
            sheet.paste(crop, (ox + 4, oy + HEAD + 4))
            dr.rectangle([ox, oy, ox + CW - 1, oy + HEAD - 1], fill=(40, 40, 40))
            dr.text((ox + 6, oy + 2), f"#{d['id']} {KO[d['category']]} {d['score']:.2f}", fill="white", font=font)
            dr.rectangle([ox, oy, ox + CW - 1, oy + CH - 1], outline=(180, 180, 180))
        sheet.save(os.path.join(out_dir, f"sheet_{s // per + 1}.jpg"), quality=88)
    print(f"모음 이미지 {(len(uniq) + per - 1) // per}장: {out_dir}")
