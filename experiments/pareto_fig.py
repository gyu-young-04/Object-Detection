# -*- coding: utf-8 -*-
# 설정 비교 그림: 가로 = 맞는 박스 수(많을수록 놓치는 게 적음), 세로 = 엄격 정밀도(애매는 틀림으로 침). 점 크기 = 같은 사진 40장을 처리하는 상대 시간.
#   채점해서 직접 계산한 설정(ablation.py)은 속이 찬 점, 별도 표본 채점으로 추정한 설정(0.25/0.20, 조각내기, 옷만 base)은 속이 빈 점으로 그린다.
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 저장소 루트 (experiments 폴더의 한 단계 위)
E = os.path.join(ROOT, "docs", "eval")
abl = json.load(open(os.path.join(ROOT, "outputs", "ablation.json"), encoding="utf-8"))

pts = []  # (이름, 맞는 박스, 정밀도, 상대 시간, 직접 계산?)
for key, title in [("-- 0.30", "기준 0.30"), ("ND 0.30", "큰 박스 제거 + 미끼"), ("ND 0.40", "+점수 0.40"), ("ND 0.50", "+점수 0.50"), ("ND 카테고리별", "+카테고리별 기준")]:
    r = abl[key]
    pts.append((title, r["correct"], r["precision"], r["queries"] / 6, True))

# 0.25 / 0.20: 구간 표본 채점으로 추정 (t020_save.py와 같은 계산)
t020 = json.load(open(os.path.join(E, "precision_labels_t020.json"), encoding="utf-8"))["boxes"]
n, op = 306, 131
for band, total in [("0.25-0.30", 131), ("0.20-0.25", 243)]:
    sub = [d for d in t020 if d["band"] == band]
    n += total
    op += total * sum(d["v"] == "OP" for d in sub) / len(sub)
    pts.append((f"점수 {band[:4]}", op, op / n, 1.0, False))
# 조각내기: 기존 박스 중 남은 294건(맞음 128) + 새 박스 157건(표본 60건 중 17건 맞음)
e2 = json.load(open(os.path.join(E, "precision_labels_e2.json"), encoding="utf-8"))["labels"]
rate = sum(v["v"] == "OP" for v in e2.values()) / len(e2)
pts.append(("사진 조각내기", 128 + 157 * rate, (128 + 157 * rate) / (294 + 157), 4.4, False))
# 옷만 base 모델(+ 미끼): devlog 12.4의 채점 결과(박스, 맞음, 시간)
pts.append(("옷만 base", 131, 131 / 279, 21 / 18, False))
pts.append(("옷만 base + 미끼", 123, 123 / 258, 29 / 18, False))

W, H = 1500, 1000
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
f = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 24)
fs = ImageFont.truetype(r"C:\Windows\Fonts\malgun.ttf", 20)
L, R, T, B = 130, 1440, 90, 800
x_min, x_max, y_min, y_max = 20, 230, 0.25, 0.85
px = lambda v: L + (v - x_min) / (x_max - x_min) * (R - L)
py = lambda v: B - (v - y_min) / (y_max - y_min) * (B - T)
d.text((L, 25), "설정별 비교: 맞는 박스 수 대 엄격 정밀도 (같은 40장, Claude 채점)", fill="black", font=f)
for xv in range(20, 231, 20):
    d.line([(px(xv), T), (px(xv), B)], fill=(230, 230, 230))
    d.text((px(xv) - 15, B + 8), str(xv), fill="black", font=fs)
for yv in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    d.line([(L, py(yv)), (R, py(yv))], fill=(230, 230, 230))
    d.text((L - 62, py(yv) - 12), f"{yv * 100:.0f}%", fill="black", font=fs)
d.rectangle([L, T, R, B], outline="black")
d.text(((L + R) / 2 - 150, B + 45), "맞는 박스 수 (많을수록 덜 놓침)", fill="black", font=f)
d.text((12, T - 45), "엄격 정밀도", fill="black", font=f)
offsets = {"기준 0.30": (16, 8), "큰 박스 제거 + 미끼": (-262, 10), "+점수 0.40": (16, -14), "+점수 0.50": (16, -14), "+카테고리별 기준": (16, -14),
           "점수 0.25": (-150, 14), "점수 0.20": (-215, -14), "사진 조각내기": (16, -34), "옷만 base": (16, -34), "옷만 base + 미끼": (-290, -40)}
for name, xv, yv, t, direct in pts:
    r = 7 + 6 * math.sqrt(t)
    cx, cy = px(xv), py(yv)
    color = (31, 119, 180) if direct else (214, 39, 40)
    if direct:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color, outline="black")
    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill="white", outline=color, width=4)
    ox, oy = offsets.get(name, (14, -10))
    d.text((cx + ox, cy + oy), f"{name} ({t:.1f}배)", fill="black", font=fs)
for k, line in enumerate(["속 찬 점(파랑): 채점해서 직접 계산 (큰 박스 제거와 미끼를 켠 상태에서 점수 기준만 바꿈).",
                             "속 빈 점(빨강): 별도 표본 채점으로 추정 (0.25/0.20은 구간 표본, 조각내기는 새 박스 표본 60건, 옷만 base는 기존 채점).",
                             "점 크기: 처리 시간 (기준 6질의 = 1.0배). 기준 박스는 현재 충돌 규칙을 적용한 301건, 추정 설정은 채점 306건에서 출발해 5건 안팎 차이가 있다."]):
    d.text((L - 100, H - 100 + 30 * k), line, fill="black", font=fs)
out = os.path.join(ROOT, "docs", "eval", "config_comparison.png")
img.save(out)
print("저장:", out)
for p in pts:
    print(f"  {p[0]:18} 맞는 박스 {p[1]:6.1f}  정밀도 {p[2] * 100:5.1f}%  시간 {p[3]:.2f}배  {'직접' if p[4] else '추정'}")

