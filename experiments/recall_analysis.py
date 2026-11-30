# -*- coding: utf-8 -*-
# 재현율 개선 시험의 박스 수 집계와, 눈으로 세기용 비교 이미지 만들기.
#   설정 = (이름 목록, 점수 기준). 이름들의 박스를 합쳐(겹침 0.5 중복 제거) 같은 카테고리 안 큰 박스 제거(0.8)를 적용한다.
#   사용: python experiments\recall_analysis.py            -> 설정별 박스 수 표
#         python experiments\recall_analysis.py sheet 사진 카테고리 설정1 설정2 ...  -> outputs\recall_sheets\ 에 한 장으로 비교
#   설정 이름 형식: "이름1+이름2@점수" (예: "book@0.30", "books+notebook@0.20")
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from merge import remove_containers, remove_duplicates

res = json.load(open(os.path.join(ROOT, "outputs", "detections_recall.json"), encoding="utf-8"))
GROUPS = {
    "book": ["book", "books", "notebook", "textbook", "book+notebook+textbook"],
    "clothes": ["clothes", "jacket", "shirt", "pants", "hoodie", "coat", "clothing", "sweater", "jeans", "jacket+shirt+pants+hoodie"],
    "bag": ["bag", "handbag", "tote bag", "backpack", "purse", "bag+handbag+backpack"],
}


def parse(cfg):
    names, thr = cfg.split("@")
    # 이름 안에 '+'가 있는 묶음 질의("book+notebook+textbook")와 합치기('&')를 구분하려고 합치기는 '&'로 쓴다
    return names.split("&"), float(thr)


def boxes(photo, cfg):
    names, thr = parse(cfg)
    pool = []
    for nm in names:
        pool += [{"category": "q", "score": b["score"], "box": b["box"]} for b in res[photo]["q"][nm] if b["score"] >= thr]
    pool = sorted(remove_duplicates(sorted(pool, key=lambda d: -d["score"])), key=lambda d: -d["score"])
    return remove_containers(pool, 0.8)


def table():
    photos = sorted(res)
    for g, names in GROUPS.items():
        print(f"\n[{g}] 사진 {len(photos)}장 박스 수 (점수 기준별)")
        print(f"{'이름':28}" + "".join(f"{t:>8.2f}" for t in (0.15, 0.20, 0.25, 0.30)))
        for nm in names:
            print(f"{nm:28}" + "".join(f"{sum(len(boxes(p, f'{nm}@{t}')) for p in photos):8d}" for t in (0.15, 0.20, 0.25, 0.30)))


def sheet(photo, cats, cfgs):
    out = os.path.join(ROOT, "outputs", "recall_sheets")
    os.makedirs(out, exist_ok=True)
    img0 = Image.open(os.path.join(ROOT, "data", photo)).convert("RGB")
    W, H = img0.size
    cols = 2 if len(cfgs) <= 4 else 3
    pw = 760 if cols == 2 else 600
    sc = pw / W
    ph = int(H * sc)
    rows = (len(cfgs) + cols - 1) // cols
    font = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 20)
    canvas = Image.new("RGB", (pw * cols, (ph + 30) * rows), "white")
    for i, cfg in enumerate(cfgs):
        panel = img0.resize((pw, ph))
        dr = ImageDraw.Draw(panel)
        bx = boxes(photo, cfg)
        for d in bx:
            x0, y0, x1, y1 = [v * sc for v in d["box"]]
            dr.rectangle([x0, y0, x1, y1], outline=(230, 40, 40), width=3)
        cx, cy = (i % cols) * pw, (i // cols) * (ph + 30)
        canvas.paste(panel, (cx, cy + 30))
        ImageDraw.Draw(canvas).text((cx + 4, cy + 3), f"{cfg}: {len(bx)}박스", fill="black", font=font)
    path = os.path.join(out, f"{os.path.splitext(photo)[0]}_{cats}.jpg")
    canvas.save(path, quality=88)
    print(path)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sheet":
        sheet(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        table()
