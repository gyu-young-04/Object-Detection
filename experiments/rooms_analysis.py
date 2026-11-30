# -*- coding: utf-8 -*-
# 내 방 사진(room1, room2) 분석: 기본 설정의 박스 수를 세고, 채점할 표본(모음 이미지)을 만든다.
#   파이프라인과 같은 순서: 카테고리마다 큰 박스 제거(0.8) -> 전체 충돌 규칙(0.7). 미끼(furn4)는 충돌 단계에 함께 넣고 결과에서는 뺀다.
#   채점 모집단 = 큰 박스 제거 + 미끼를 켠 점수 0.30 이상 박스. 표시 기준(0.40, 0.50, 카테고리별)은 이 모집단의 부분집합이다.
#   표본 추출: 점수 0.40 이상은 전부, 0.30~0.40은 무작위 N건(seed 3). 가중치로 되돌려 정밀도를 추정한다(rooms_save.py).
import json
import os
import random
import statistics
import sys
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_conflicts, remove_containers

CATS = ["clothes", "book", "bag", "bottle", "shoes", "box"]
KO = {"clothes": "옷", "book": "책", "bag": "가방", "bottle": "병", "shoes": "신발", "box": "상자"}
CATTHR = {"clothes": 0.55, "book": 0.30, "bag": 0.30, "bottle": 0.50, "shoes": 0.30, "box": 0.45}  # 40장에서 사전 규칙으로 정한 값(고정)
N_LOW = int(sys.argv[1]) if len(sys.argv) > 1 else 70
res = json.load(open(os.path.join(ROOT, "outputs", "detections_rooms.json"), encoding="utf-8"))
print(f"사진 {len(res)}장, 사진당 시간 중앙값 {statistics.median(r['seconds'] for r in res.values()):.0f}초 (6카테고리 + 미끼 1번 = 7질의)")


def final_boxes(photo, N=True, D=True):
    dets = []
    for c in CATS:
        group = [{"category": c, "score": b["score"], "box": b["box"], "photo": photo, "kind": "t"} for b in res[photo]["boxes"][c]]
        dets += remove_containers(group, 0.8) if N else group
    if D:
        dets += [{"category": "decoy", "score": b["score"], "box": b["box"], "photo": photo, "kind": "d"} for b in res[photo]["boxes"]["furn4"]]
    return [d for d in remove_conflicts(dets, 0.7) if d["kind"] == "t"]


photos = sorted(res)
pop = []
for p in photos:
    pop += final_boxes(p)
raw_n = sum(len(res[p]["boxes"][c]) for p in photos for c in CATS)
base_n = sum(len(final_boxes(p, False, False)) for p in photos)
print(f"\n원래 박스 {raw_n} -> 충돌 규칙만 {base_n} -> 큰 박스 제거 + 미끼 {len(pop)}건")
for room in ("room1", "room2"):
    sub = [d for d in pop if d["photo"].startswith(room)]
    n_ph = sum(1 for p in photos if p.startswith(room))
    print(f"  {room}: 사진 {n_ph}장, 박스 {len(sub)}건 (사진당 {len(sub) / n_ph:.1f}), 카테고리 {dict(Counter(KO[d['category']] for d in sub))}")
for title, rule in [("점수 0.30", lambda d: True), ("점수 0.40", lambda d: d["score"] >= 0.40), ("점수 0.50", lambda d: d["score"] >= 0.50),
                    ("카테고리별 기준", lambda d: d["score"] >= CATTHR[d["category"]])]:
    print(f"  {title:10} 박스 {sum(1 for d in pop if rule(d))}")

hi = [d for d in pop if d["score"] >= 0.40]
lo = [d for d in pop if d["score"] < 0.40]
random.seed(3)
lo_s = random.sample(lo, min(N_LOW, len(lo)))
sample = sorted(hi + lo_s, key=lambda d: (d["category"], d["photo"], d["box"][1]))
for i, d in enumerate(sample, 1):
    d["id"] = i
    d["stratum"] = "hi" if d["score"] >= 0.40 else "lo"
print(f"\n채점 표본: 0.40 이상 전부 {len(hi)}건 + 0.30~0.40 무작위 {len(lo_s)}건(전체 {len(lo)}건) = {len(sample)}건")
out_dir = os.path.join(ROOT, "outputs", "rooms_review")
os.makedirs(out_dir, exist_ok=True)
for f in os.listdir(out_dir):
    os.remove(os.path.join(out_dir, f))
json.dump({"n_hi": len(hi), "n_lo": len(lo), "boxes": [{k: d[k] for k in ("id", "photo", "category", "score", "box", "stratum")} for d in sample]},
          open(os.path.join(out_dir, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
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
print(f"모음 이미지 {(len(sample) + per - 1) // per}장: {out_dir}")
