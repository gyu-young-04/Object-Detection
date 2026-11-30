# -*- coding: utf-8 -*-
# E2 분석: 조각내기로 새로 잡힌 박스는 몇 개이고 어떤 것인가, 기존 채점 박스는 그대로 남는가. 채점용 모음 이미지를 만든다.
#   합치는 규칙: 기존 박스(전체 사진 결과) + 조각 박스(잘린 박스 제외)를 카테고리마다 중복 제거(겹침 0.5, 점수 높은 쪽)한 뒤 충돌 규칙(겹침 0.7, 점수 높은 쪽)
import json
import os
import random
import statistics
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import box_area, iou, remove_conflicts, remove_duplicates

E = os.path.join(ROOT, "docs", "eval")
CONTROL = {"web7.webp", "web8.webp"}
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}
e2 = json.load(open(os.path.join(ROOT, "outputs", "detections_e2.json"), encoding="utf-8"))

base = {}  # 기존 채점 박스(전체 사진)
for dj, lj in [("detections_labeled.json", "precision_labels.json"), ("detections_labeled_new20.json", "precision_labels_new20.json"),
               ("detections_labeled_set2.json", "precision_labels_set2.json")]:
    det = json.load(open(os.path.join(E, dj), encoding="utf-8"))
    lab = json.load(open(os.path.join(E, lj), encoding="utf-8"))["labels"]
    for name, r in det.items():
        if name in CONTROL or name not in e2:
            continue
        base[name] = [{"category": d["category"], "score": d["score"], "box": d["box"], "photo": name, "v": "OP" if lab[name][str(i)]["v"] in "OP" else lab[name][str(i)]["v"], "src": "base"}
                      for i, d in enumerate(r["detections"], 1)]
print(f"사진 {len(base)}장, 사진당 조각 시간 중앙값 {statistics.median(r['seconds'] for r in e2.values()):.0f}초 (4조각 x 6카테고리 = 24번 질의)")

n_tile = sum(len(r["boxes"]) for r in e2.values())
n_trunc = sum(1 for r in e2.values() for b in r["boxes"] if b["truncated"])
print(f"조각에서 나온 박스 {n_tile}건 중 잘린 박스 {n_trunc}건 (버림)")

merged_all, new_boxes, lost = [], [], Counter()
kept = Counter()
for name, ts in base.items():
    tile = [{"category": b["category"], "score": b["score"], "box": b["box"], "photo": name, "src": "tile"} for b in e2[name]["boxes"] if not b["truncated"]]
    dets = []
    for cat in KO:
        dets += remove_duplicates([d for d in ts + tile if d["category"] == cat], 0.5)
    out = remove_conflicts(dets, 0.7)
    merged_all += out
    for t in ts:  # 기존 채점 박스가 위치(같은 카테고리, 겹침 0.5 초과)로 남았는가
        (kept if any(o["category"] == t["category"] and iou(o["box"], t["box"]) > 0.5 for o in out) else lost)[t["v"]] += 1
    new_boxes += [o for o in out if o["src"] == "tile" and not any(t["category"] == o["category"] and iou(t["box"], o["box"]) > 0.5 for t in ts)]
print(f"\n기존 채점 박스 306건 중 남은 것: 맞음 {kept['OP']}, 애매 {kept['A']}, 틀림 {kept['X']} / 사라진 것: 맞음 {lost['OP']}, 애매 {lost['A']}, 틀림 {lost['X']}")
print(f"조각에서 새로 생긴 박스(채점 안 된 것) {len(new_boxes)}건: {dict(Counter(KO[d['category']] for d in new_boxes))}")
sizes = {}
for d in new_boxes:
    W, H = e2[d["photo"]]["size"]
    sizes[id(d)] = box_area(d["box"]) / (W * H)
print(f"  새 박스의 사진 대비 넓이 중앙값 {statistics.median(sizes.values()) * 100:.1f}% (기존 박스 중앙값 {statistics.median(box_area(t['box']) / (e2[t['photo']]['size'][0] * e2[t['photo']]['size'][1]) for ts in base.values() for t in ts) * 100:.1f}%)")
print(f"  새 박스 점수 중앙값 {statistics.median(d['score'] for d in new_boxes):.2f}")

random.seed(21)
sample = random.sample(new_boxes, 60) if len(new_boxes) > 60 else list(new_boxes)
sample.sort(key=lambda d: (d["category"], d["photo"], d["box"][1]))
for i, d in enumerate(sample, 1):
    d["id"] = i
out_dir = os.path.join(ROOT, "outputs", "e2_review")
os.makedirs(out_dir, exist_ok=True)
json.dump({"new_total": len(new_boxes), "boxes": [{k: d[k] for k in ("id", "photo", "category", "score", "box")} for d in sample]}, open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 22)
CW, CH, HEAD, COLS, ROWS = 400, 330, 30, 4, 3
per = COLS * ROWS
for s in range(0, len(sample), per):
    chunk = sample[s:s + per]
    sheet = Image.new("RGB", (COLS * CW, ROWS * CH), (245, 245, 245))
    dr = ImageDraw.Draw(sheet)
    for k, d in enumerate(chunk):
        img = Image.open(os.path.join(ROOT, "data", d["photo"])).convert("RGB")
        x1, y1, x2, y2 = d["box"]
        pw, ph = (x2 - x1) * 0.15 + 12, (y2 - y1) * 0.15 + 12
        cx1, cy1, cx2, cy2 = max(0, x1 - pw), max(0, y1 - ph), min(img.width, x2 + pw), min(img.height, y2 + ph)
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
print(f"\n채점용 박스 {len(sample)}건 -> 모음 이미지 {(len(sample) + per - 1) // per}장 ({out_dir})")
