# -*- coding: utf-8 -*-
# 웹 사진 40장에서 OWLv2 large와 OmDet-Turbo 확인: web_owl_analysis.py와 같은 방식으로, 두 모델의 박스를 기존 채점(같은 카테고리, 겹침 0.5 초과)과 짝짓고
#   짝이 없는 새 박스는 모음 이미지(outputs/web_models_review)로 만들어 채점한다. 채점 저장: web_models_save.py -> docs/eval/precision_labels_web_models.json
#   시스템마다 그 카테고리 박스만 바꾸고 나머지 카테고리는 기본(DINO, 점수 0.30)으로 둔다. 충돌 규칙(0.7)까지 거친 최종 박스에서 그 카테고리를 센다.
# 사용: python experiments\web_models_analysis.py [채점할 새 박스 상한]
import json
import math
import os
import random
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import iou, remove_conflicts, remove_containers, remove_duplicates

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
CATS = ["clothes", "book", "bag", "bottle", "shoes", "box"]
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}
MAX_SHEET = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
LOAD = lambda f: json.load(open(os.path.join(ROOT, "outputs", f), encoding="utf-8"))
var = LOAD("detections_variants.json")
SRC = {"dino": LOAD("detections_web_recall.json"), "owl": LOAD("detections_owlv2_web.json"), "large": LOAD("detections_owlv2_large_web.json"), "omdet": LOAD("detections_omdet_web.json")}
photos = sorted(p for p in SRC["large"] if p in var and p in SRC["dino"] and p in SRC["omdet"] and p in SRC["owl"])
print(f"웹 사진 {len(photos)}장")

pool = []
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        if name in CONTROL:
            continue
        for i, d in enumerate(r["detections"], 1):
            pool.append({"photo": name, "category": d["category"], "box": d["box"], "v": "OP" if lab[name][str(i)]["v"] in "OP" else lab[name][str(i)]["v"]})
for fn in ("precision_labels_variants.json", "precision_labels_web_recall.json", "precision_labels_web_owl.json", "precision_labels_web_owl2.json", "precision_labels_web_models.json", "precision_labels_web_models2.json"):
    path = os.path.join(E, fn)
    if os.path.exists(path):
        pool += [{"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]} for x in json.load(open(path, encoding="utf-8"))["labels"]]
for x in json.load(open(os.path.join(E, "precision_labels_base_new71.json"), encoding="utf-8"))["boxes"]:
    pool.append({"photo": x["photo"], "category": x["category"], "box": x["box"], "v": x["v"]})
for x in json.load(open(os.path.join(E, "precision_labels_t020.json"), encoding="utf-8"))["boxes"]:
    pool.append({"photo": x["photo"], "category": x["category"], "box": x["box"], "v": "OP" if x["v"] in "OP" else x["v"]})
for ph, rows in json.load(open(os.path.join(E, "precision_labels_garment_new24.json"), encoding="utf-8"))["labels"].items():
    for x in rows.values():
        pool.append({"photo": ph, "category": "clothes", "box": x["box"], "v": "OP" if x["v"] in "OP" else x["v"]})
by_photo = {}
for p in pool:
    by_photo.setdefault(p["photo"], []).append(p)
print(f"채점 풀 {len(pool)}건")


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


def sys_boxes(photo, src, name, thr):
    boxes = SRC[src][photo]["q"][name] if name in SRC[src][photo]["q"] else var[photo]["text"][name]["0.25"]
    pool_ = [{"category": "q", "score": b["score"], "box": b["box"]} for b in boxes if b["score"] >= thr and b["box"][2] > b["box"][0] and b["box"][3] > b["box"][1]]
    return sorted(remove_duplicates(sorted(pool_, key=lambda d: -d["score"])), key=lambda d: -d["score"])


def final(cat, src, name, thr):
    out = []
    for ph in photos:
        dets = []
        for c in CATS:
            if c == cat:
                group = [{"category": c, "score": b["score"], "box": b["box"], "photo": ph} for b in sys_boxes(ph, src, name, thr)]
            else:
                group = [{"category": c, "score": b["score"], "box": b["box"], "photo": ph} for b in var[ph]["text"][c]["0.25"]]
            dets += remove_containers(group, 0.8)
        for d in remove_conflicts(dets, 0.7):
            if d["category"] == cat:
                d["v"] = label_of(ph, cat, d["box"])
                out.append(d)
    return out


# (표시 이름, 모델, 질의 이름, 점수 기준). 점수 기준은 내 방 35장 곡선에서 덮은 비율을 맞춘 값(large 0.15, OmDet 0.20)과 웹에서 쓰던 OWLv2 base 0.30
SYSTEMS = {}
for cat in ("clothes", "book", "bag"):
    SYSTEMS[cat] = [(f"DINO {cat}@0.30 (기본)", "dino", cat, 0.30), (f"OWL base {cat}@0.30", "owl", cat, 0.30), (f"OWL base {cat}@0.20", "owl", cat, 0.20),
                    (f"OWL large {cat}@0.15", "large", cat, 0.15), (f"OWL large {cat}@0.30", "large", cat, 0.30), (f"OmDet {cat}@0.20", "omdet", cat, 0.20)]
unlabeled = []
for cat, systems in SYSTEMS.items():
    print(f"\n--- {KO[cat]}")
    found, rows = {}, []
    for disp, src, nm, thr in systems:
        sub = final(cat, src, nm, thr)
        cv = Counter(b["v"] for b in sub)
        found[disp] = [b for b in sub if b["v"] == "OP"]
        rows.append((disp, len(sub), cv))
        unlabeled += [b for b in sub if b["v"] is None]
    clusters = []
    for ops in found.values():
        for b in ops:
            if not any(c0["photo"] == b["photo"] and iou(c0["box"], b["box"]) > 0.5 for c0 in clusters):
                clusters.append(b)
    P = len(clusters)
    print(f"  풀(모든 시스템이 찾은 서로 다른 맞는 박스) {P}건")
    print(f"  {'시스템':26} {'박스':>4} {'맞음':>4} {'애매':>4} {'틀림':>4} {'채점X':>5} {'엄격 정밀도':>12} {'상대 재현율(맞음/풀)':>18}")
    for name, n, cv in rows:
        n_l = n - cv[None]
        lo, hi = wilson(cv["OP"], n_l)
        print(f"  {name:26} {n:4} {cv['OP']:4} {cv['A']:4} {cv['X']:4} {cv[None]:5} {(cv['OP'] / n_l * 100 if n_l else 0):6.1f}% ({lo * 100:2.0f}~{hi * 100:2.0f}) {(cv['OP'] / P * 100 if P else 0):10.0f}%")

uniq = []
for b in unlabeled:
    if not any(u["photo"] == b["photo"] and u["category"] == b["category"] and iou(u["box"], b["box"]) > 0.5 for u in uniq):
        uniq.append(b)
print(f"\n채점 안 된 박스 {len(unlabeled)}건 -> 중복 정리 후 {len(uniq)}건")
if uniq:
    if len(uniq) > MAX_SHEET:
        random.seed(7)
        uniq = random.sample(uniq, MAX_SHEET)
        print(f"  상한 {MAX_SHEET}건으로 무작위 표본")
    uniq.sort(key=lambda d: (d["category"], d["photo"], d["box"][1]))
    for i, d in enumerate(uniq, 1):
        d["id"] = i
    out_dir = os.path.join(ROOT, "outputs", "web_models_review")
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
