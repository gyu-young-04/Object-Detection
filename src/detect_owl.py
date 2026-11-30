# [detect_owl.py] 두 번째 탐지 모델 OWLv2. detect.py(Grounding DINO)와 같은 모양의 결과를 돌려준다. "더 찾기"에서 쓴다.
#   Grounding DINO와 다른 점: (1) 질의를 여러 개 넣어도 사진을 한 번만 처리한다(질의가 늘어도 시간이 거의 안 는다),
#   (2) 사진을 정사각형으로 패딩해 960x960으로 본다(작은 물건을 더 잘 잡는다), (3) 점수 척도가 달라서 Grounding DINO의 점수 기준을 그대로 쓰면 안 된다.
#   실험 근거는 docs/devlog.md의 "다른 탐지 모델 비교(OWLv2)".
#   이미지 전처리기(Owlv2ImageProcessor)가 scipy를 요구해서, 설치 없이 쓰려고 전처리와 박스 변환을 직접 구현했다.
import numpy as np
import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

MODEL_ID = "google/owlv2-base-patch16-ensemble"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)  # CLIP 평균
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)  # CLIP 표준편차


def load_owl():
    # 모델과 글자 처리기(tokenizer가 들어 있는 processor)를 불러온다. 처음에는 약 590MB를 내려받는다.
    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


def detect_owl(image, categories, processor, model, min_score=0.05):
    # 사진 한 장에서 categories(여러 개 가능)를 한 번에 찾는다. min_score 이상인 박스를 전부 돌려준다.
    # 돌려주는 모양은 detect()와 같다: [{"category": 요청한 이름, "score": 점수, "box": [x1, y1, x2, y2]}, ...]
    W, H = image.size
    S = max(W, H)
    # 1) 긴 변에 맞춰 정사각형으로 만들기(남는 곳은 회색 0.5), 2) 960x960으로 줄이기, 3) 평균/표준편차로 정규화
    arr = np.full((S, S, 3), 0.5, dtype=np.float32)
    arr[:H, :W] = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    square = Image.fromarray((arr * 255).astype(np.uint8)).resize((960, 960), Image.BILINEAR)
    pixels = (np.asarray(square, dtype=np.float32) / 255.0 - MEAN) / STD
    pixel_values = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
    tok = processor.tokenizer(list(categories), padding="max_length", max_length=16, truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"], pixel_values=pixel_values)
    scores = torch.sigmoid(out.logits[0])  # (후보 박스 수, 카테고리 수): 후보마다 카테고리별 점수
    b = out.pred_boxes[0]  # (가운데 x, 가운데 y, 너비, 높이), 정사각형 기준 0~1
    xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], dim=1) * S  # 원래 사진 좌표
    found = []
    for j, cat in enumerate(categories):
        for i in torch.nonzero(scores[:, j] >= min_score).flatten().tolist():
            found.append({"category": cat, "score": round(float(scores[i, j]), 3), "box": [round(float(v), 1) for v in xyxy[i].tolist()]})
    return found
