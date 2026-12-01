# [findmore.py] "더 찾기": 기본 결과(Grounding DINO, 보수적)에 없는 물건을 OWLv2로 더 찾아서 따로 저장한다.
#   흐름: 기본 결과 JSON 읽기 -> 사진마다 OWLv2로 카테고리 6개를 한 번에 질의 -> 카테고리별 점수 기준으로 거르기 -> 중복/포개짐 정리
#         -> 기본 박스와 같은 위치(같은 카테고리, 겹침 0.5 초과)인 박스는 버리기 -> 목적지 붙이기 -> outputs/findmore_results.json
#   반대로 "기본 박스 중 OWLv2가 못 찾은 것"(unconfirmed)도 함께 저장한다. 두 모델이 모두 찾은 박스보다 맞는 비율이 낮아서 "확인 필요"로 표시하는 데 쓴다.
#   화면(app.py)은 이 파일이 있으면 "더 찾기" 체크로 이 박스들을 점선으로 더 보여주고, 확인 필요 박스에 표시를 단다. 모델을 돌리는 것은 이 파일뿐이다.
# 실행: python src\findmore.py   (처음에는 OWLv2 약 590MB를 내려받는다. 사진당 약 8초)
import json
import os
import time

from PIL import Image

from detect_owl import detect_owl, load_owl
from merge import iou, remove_containers, remove_duplicates
from rules import attach_destination

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATEGORIES = ["clothes", "book", "bag", "bottle", "shoes", "box"]
# OWLv2 점수 기준 (카테고리별). Grounding DINO의 0.30과 같은 숫자가 아니다(점수 척도가 다름).
#   근거: 내 방 12장과 웹 40장에서 정밀도와 재현율을 본 값(옷 0.15, 책 0.20 ~ 0.30, 가방 0.20 ~ 0.30).
#   병/신발/상자는 웹 40장에서 0.20과 0.30을 비교했고(병 0.30이 정밀도 50%, 상자 0.30은 53%, 0.20은 재현율이 더 높음, 신발은 비슷) 그 사이인 0.25로 두었다.
MIN_SCORE = {"clothes": 0.15, "book": 0.20, "bag": 0.25, "bottle": 0.25, "shoes": 0.25, "box": 0.25}
SAME_IOU = 0.5  # 기본 결과의 박스와 이 이상 겹치면 이미 찾은 물건으로 본다
BASE_PATHS = [  # app.py의 RESULTS_PATHS와 같은 기본 결과들
    os.path.join(ROOT, "outputs", "detections_new20_400_nocontain.json"),
    os.path.join(ROOT, "outputs", "detections_set2_400_nocontain.json"),
]
OUT_PATH = os.path.join(ROOT, "outputs", "findmore_results.json")


def find_more(image, base_detections, processor, model):
    # 한 사진에서 두 가지를 돌려준다.
    #   extras      : 기본 결과(base_detections)에 없는 박스 (각 박스에 "extra": True와 목적지 정보가 붙는다)
    #   unconfirmed : 기본 박스 중 OWLv2가 같은 위치(같은 카테고리, 겹침 0.5 초과)에서 찾지 못한 것의 좌표 목록
    #                 ("DINO만 찾은 박스". 웹 40장에서 이런 박스는 맞는 비율이 낮았다: 옷 23%, 책 30%, 가방 46%)
    found = detect_owl(image, CATEGORIES, processor, model, min_score=min(MIN_SCORE.values()))
    extras = []
    unconfirmed = []
    for cat in CATEGORIES:
        mine = [d for d in found if d["category"] == cat and d["score"] >= MIN_SCORE[cat]]
        mine = remove_containers(remove_duplicates(mine))
        for d in mine:
            if not any(b["category"] == cat and iou(b["box"], d["box"]) > SAME_IOU for b in base_detections):
                d["extra"] = True
                extras.append(d)
        for b in base_detections:
            if b["category"] == cat and not any(iou(b["box"], d["box"]) > SAME_IOU for d in mine):
                unconfirmed.append(b["box"])
    attach_destination(extras)
    return extras, unconfirmed


if __name__ == "__main__":
    base = {}
    for path in BASE_PATHS:
        with open(path, encoding="utf-8") as f:
            base.update(json.load(f))
    processor, model = load_owl()
    result = {}
    for n, (name, r) in enumerate(base.items(), 1):
        t0 = time.time()
        image = Image.open(os.path.join(ROOT, "data", name)).convert("RGB")
        shown = remove_containers(r["detections"])  # 화면(app.py)이 실제로 보여주는 기본 박스와 비교한다
        extras, unconfirmed = find_more(image, shown, processor, model)
        result[name] = {"detections": extras, "unconfirmed": unconfirmed}
        print(f"[{n}/{len(base)}] {name}: 기본 {len(r['detections'])}건 + 더 찾기 {len(extras)}건, 확인 필요 {len(unconfirmed)}건 ({time.time() - t0:.0f}초)", flush=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("저장:", OUT_PATH)
