# -*- coding: utf-8 -*-
# OWLv2의 웹 사진 40장 확인: 내 방에서 크게 좋았던 OWLv2가 웹 사진에서도 Grounding DINO 기본 설정보다 나은지 본다. web_recall_analysis.py와 같은 방식이다.
#   시스템마다 그 카테고리 박스만 바꾸고 나머지 5개 카테고리는 기본(DINO, 점수 0.30)으로 둔다. 충돌 규칙(0.7)까지 거친 최종 박스에서 그 카테고리를 세고,
#   기존 채점과 "같은 카테고리, 겹침 0.5 초과"로 짝지어 판정을 붙인다. 짝이 없는 박스는 모음 이미지(outputs/web_owl_review)로 만들어 채점한다.
#   채점 저장: web_owl_save.py -> docs/eval/precision_labels_web_owl.json, 그 뒤 다시 실행하면 정밀도가 완성된다.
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
MAX_SHEET = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6  # 채점할 새 박스 수 상한(넘으면 무작위 표본)
MODE = sys.argv[2] if len(sys.argv) > 2 else "main"  # "main": 옷/책/가방, "rest": 병/신발/상자 (채점 모음과 저장 파일이 따로다)
var = json.load(open(os.path.join(ROOT, "outputs", "detections_variants.json"), encoding="utf-8"))
dino = json.load(open(os.path.join(ROOT, "outputs", "detections_web_recall.json"), encoding="utf-8"))
owl = json.load(open(os.path.join(ROOT, "outputs", "detections_owlv2_web.json"), encoding="utf-8"))
SRC = {"dino": dino, "owl": owl}
photos = sorted(p for p in owl if p in var and p in dino)
print(f"OWLv2 웹 결과가 있는 사진 {len(photos)}장")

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
for fn in ("precision_labels_variants.json", "precision_labels_web_recall.json", "precision_labels_web_owl.json", "precision_labels_web_owl2.json"):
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
    boxes = SRC[src][photo]["q"][name] if name in SRC[src][photo]["q"] else var[photo]["text"][name]["0.25"]  # DINO 기본 카테고리는 변형 시험 결과(점수 0.30 이상)에서 가져온다
    pool_ = [{"category": "q", "score": b["score"], "box": b["box"]} for b in boxes if b["score"] >= thr]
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


# (표시 이름, 모델, 질의 이름, 점수 기준)
SYSTEMS = {
    "clothes": [("DINO clothes@0.30 (기본)", "dino", "clothes", 0.30), ("OWL clothes@0.30", "owl", "clothes", 0.30), ("OWL clothes@0.15", "owl", "clothes", 0.15)],
    "book": [("DINO book@0.30 (기본)", "dino", "book", 0.30), ("OWL book@0.30", "owl", "book", 0.30)],
    "bag": [("DINO bag@0.30 (기본)", "dino", "bag", 0.30), ("DINO handbag@0.30", "dino", "handbag", 0.30), ("OWL bag@0.30", "owl", "bag", 0.30), ("OWL handbag@0.20", "owl", "handbag", 0.20)],
}
if MODE == "rest":
    SYSTEMS = {
        "bottle": [("DINO bottle@0.30 (기본)", "dino", "bottle", 0.30), ("OWL bottle@0.30", "owl", "bottle", 0.30), ("OWL bottle@0.20", "owl", "bottle", 0.20)],
        "shoes": [("DINO shoes@0.30 (기본)", "dino", "shoes", 0.30), ("OWL shoes@0.30", "owl", "shoes", 0.30), ("OWL shoes@0.20", "owl", "shoes", 0.20)],
        "box": [("DINO box@0.30 (기본)", "dino", "box", 0.30), ("OWL box@0.30", "owl", "box", 0.30), ("OWL box@0.20", "owl", "box", 0.20)],
    }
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
    out_dir = os.path.join(ROOT, "outputs", "web_owl_review" + ("" if MODE == "main" else "2"))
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



