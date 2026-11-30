# -*- coding: utf-8 -*-
# 내 방 사진 보충 채점: 카테고리별 기준(책, 가방, 신발은 0.30부터)이 쓰는 0.30~0.40 구간의 책, 가방, 신발 박스를 표본이 아니라 전부 채점하려고,
# rooms_analysis.py의 표본에 없던 박스를 번호 131부터 모음 이미지로 만든다(기존 번호는 그대로).
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_conflicts, remove_containers

KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}
CENSUS = {"book", "bag", "shoes"}
res = json.load(open(os.path.join(ROOT, "outputs", "detections_rooms.json"), encoding="utf-8"))
idx = json.load(open(os.path.join(ROOT, "outputs", "rooms_review", "index.json"), encoding="utf-8"))
have = idx["boxes"]
pop = []
for p in sorted(res):
    dets = []
    for c in KO:
        dets += remove_containers([{"category": c, "score": b["score"], "box": b["box"], "photo": p, "kind": "t"} for b in res[p]["boxes"][c]], 0.8)
    dets += [{"category": "decoy", "score": b["score"], "box": b["box"], "photo": p, "kind": "d"} for b in res[p]["boxes"]["furn4"]]
    pop += [d for d in remove_conflicts(dets, 0.7) if d["kind"] == "t"]
extra = [d for d in pop if d["category"] in CENSUS and d["score"] < 0.40
         and not any(h["photo"] == d["photo"] and h["category"] == d["category"] and h["box"] == d["box"] for h in have)]
extra.sort(key=lambda d: (d["category"], d["photo"], d["box"][1]))
for i, d in enumerate(extra, 131):
    d["id"] = i
print(f"보충 채점 박스 {len(extra)}건 (번호 131~{130 + len(extra)}), 카테고리 {sorted({d['category'] for d in extra})}")
json.dump([{k: d[k] for k in ("id", "photo", "category", "score", "box")} for d in extra], open(os.path.join(ROOT, "outputs", "rooms_review", "index_extra.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 22)
CW, CH, HEAD, COLS, ROWS = 400, 330, 30, 4, 3
per = COLS * ROWS
for s in range(0, len(extra), per):
    chunk = extra[s:s + per]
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
    sheet.save(os.path.join(ROOT, "outputs", "rooms_review", f"extra_{s // per + 1}.jpg"), quality=88)
print("모음 이미지", (len(extra) + per - 1) // per, "장: outputs/rooms_review/extra_*.jpg")
