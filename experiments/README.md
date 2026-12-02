# experiments — 실험 스크립트

설계프로젝트2에서 "학습 없이 설정만으로 탐지 정밀도를 얼마나 올릴 수 있나"를 확인하려고 돌린 스크립트 모음이다. 결과와 해석은 `docs/devlog.md`와 `docs/plan.md` 12절에 있고, 이 폴더는 그 숫자를 **다시 만들 수 있게** 남겨 둔 것이다. 앱 코드(`src/`)와 달리 일회성 분석용이라 정리 수준이 낮다.

## 실행 방법

저장소 루트에서 가상환경 파이썬으로 실행한다. 스크립트는 자기 위치를 기준으로 저장소 루트를 찾으므로 어디서 실행해도 된다.

```powershell
.\venv\Scripts\python.exe experiments\score_bands.py
```

한글이 깨지면 먼저 `$env:PYTHONIOENCODING='utf-8'`을 설정한다.

## 준비물과 주의

- `data/`(사진)와 `outputs/`(모델 결과 JSON, 검수 이미지)는 개인 사진과 큰 파일이라 **저장소에 없다(gitignore)**. 모델을 돌리는 스크립트(`run_*`, `time_methods`, `timing_base`)를 먼저 실행해야 `outputs/`가 생기고, 분석 스크립트는 그 결과를 읽는다.
- 채점 결과는 저장소의 `docs/eval/*.json`에 있다. `*_save.py` 안의 번호 목록(OP/A/X)은 채점 당시 모음 이미지의 번호와 짝이 맞는 것이라, 이미지를 다시 만들면 번호가 같아야 한다(`index.json` 순서 고정).
- 모델 실행은 CPU에서 사진당 17~28초이고 컴퓨터 상태에 따라 흔들린다. 시간 측정은 컴퓨터를 다른 일에 쓰지 않을 때 돌린다.
- 이 폴더로 옮긴 뒤 **모두 다시 실행해 보지는 않았다.** 전체 문법 검사와 `score_bands`, `cat_thresholds`, `order_check`, `e1d_analysis`, `e1d_time`, `wrong_types` 실행만 확인했다. 오래된 스크립트는 그 사이 바뀐 코드와 안 맞을 수 있다.
- 채점자는 Claude(사용자 검수 전)이며, 사용자 판정은 `data/feedback.json`(gitignore)에 있다.

## 스크립트 지도

### 모델을 돌려 `outputs/`를 만드는 것 (GPU 없이 느림)

| 스크립트 | 하는 일 |
|---|---|
| `run_t020.py` | 점수 0.20 이상으로 40장을 한 번 돌려 저장(0.25, 0.30은 나중에 잘라 비교) |
| `run_e1.py` | 카테고리 후보 9개(cup, bowl, glass jar, cushion, blanket, basket, chair, picture frame, phone)를 하나씩 질의 |
| `run_e1b.py` | 미끼 후보 9개(drawer, cabinet, shelf 등)와 묶음 질의(`cushion. blanket.` 등) |
| `run_e1d.py` | 가구 미끼를 섞은 묶음 질의와 시간 측정 |
| `run_base_all.py`, `timing_base.py` | tiny와 base 모델 비교(결과, 속도) |
| `time_methods.py` | 해상도(`t1`)와 배치 처리(`t2`)의 시간·정확도 검증 |
| `run_e2.py` | 사진 조각내기(겹치는 4조각)로 카테고리 6개를 조각마다 질의 (사진당 약 90초) |
| `run_variants.py` | 카테고리 이름 변형 13개와 text_threshold 5개 값을 40장에 질의 (사진당 약 1분) |
| `run_rooms.py` | 내 방 사진(`data/room1_*`, `room2_*`)에 기본 6개와 미끼 묶음을 질의 |

### 분석 (저장된 결과와 채점으로 계산, 모델 필요 없음)

| 주제 | 스크립트 |
|---|---|
| 점수 기준 | `t020_analysis.py`(채점용 이미지), `t020_save.py`(채점 저장·추정), `score_bands.py`(구간별 정밀도), `cat_thresholds.py`(카테고리별 기준 규칙), `threshold_vs_base.py` |
| 미끼(경쟁 이름) | `e1_analysis.py`, `e1_followup.py`, `e1_save.py`, `e1b_analysis.py`, `e1d_analysis.py`, `e1d_time.py`, `combo_test.py` |
| 미끼 박스 자체 평가 | `decoy_survivors.py`(개수), `decoy_sheets.py`(채점용 이미지), `decoy_save.py`(채점 저장·정밀도) |
| 틀린 박스 유형 | `wrong_notes.py`(메모 모음), `wrong_types.py`(유형 분류) |
| 모델 크기 | `compare_base.py`, `base_sheets.py`, `base_final.py`, `user_vs_base.py` |
| 옷 표현 | `garment_new_boxes.py`, `garment_compare.py` |
| 조각내기 | `e2_analysis.py`(새 박스 집계, 채점용 이미지), `e2_save.py`(채점 저장·정밀도) |
| 설정별 기여도 | `ablation.py`(큰 박스 제거·미끼·점수 기준 조합과 부트스트랩 구간, `outputs/ablation.json`), `pareto_fig.py`(`docs/eval/config_comparison.png`) |
| 채점자 일치도 | `agreement.py`(사용자 판정 대 Claude 채점, Cohen의 카파) |
| 이름 변형 | `variants_analysis.py`(정밀도, 상대 재현율, 채점용 이미지), `variants_save.py`(채점 저장) |
| 내 방 사진 | `rooms_analysis.py`(박스 수, 층화 표본 채점 이미지), `rooms_extra.py`(보충 채점), `rooms_save.py`(채점 저장, 사전 규칙 비교) |
| 순서 | `order_check.py`(카테고리 순서를 바꿔도 최종 박스가 같은가) |
| 크기·편향 | `size_filter_check.py`, `size_by_category.py`, `photo_bias.py`, `bias_sensitivity.py`, `selection_bias.py`, `skipped.py`, `per_category.py` |
| 사용자 vs AI 채점 | `compare_user_ai.py` |
| 포개진 박스 | `nested_pairs.py`, `check_containers.py` |

## 결과 한 줄 요약 (2026-11-27 기준, 같은 40장)

- 점수 구간: 0.30~0.40은 정밀도가 안 오르고 0.50 이상에서 75.9%
- 미끼: cushion + shelf + comforter + blanket은 틀린 박스 40% 제거, 맞는 박스 3.8% 손실. 한 문장 묶음은 질의 1번 시간
- 미끼 박스 자체 정밀도: pillow 91%, shelf 58%, cushion 10%
- 시간: 해상도를 낮추면 맞는 박스를 잃고, 배치 처리는 약 -22%, 카테고리 순서는 총 시간과 결과를 바꾸지 않음
- 조각내기(E2): 새 박스 157건, 표본 정밀도 28%(같은 점수 구간 원래 박스와 비슷), 맞는 박스 약 +31%, 시간 약 4배
- 설정별 기여도: 점수 기준이 정밀도를 좌우하고 미끼는 +1.8%p, 큰 박스 제거는 0과 구별 안 됨. 채점자 카파 0.84(애매 제외)
- 카테고리 이름: 구체적 이름은 정밀도 소폭 상승·재현율 손실, text_threshold는 결과에 영향 없음
- 카테고리별 점수 기준은 내 방 사진 검증에서 지지되지 않았다(room2 -21.1%p). 내 방 0.30 정밀도는 55.8%.
- 내 방 재현율(눈으로 센 값, 12장): 옷 29%, 책 2%, 가방 0%, 병 64%, 상자 58% (ooms_recall.py, docs/eval/recall_rooms.json)
- 재현율 개선(내 방 12장): `run_recall.py`(이름 21가지를 점수 0.15까지), `recall_analysis.py`(박스 수, 비교 이미지), `recall_eval.py`(영역 채점). 책 books@0.20 덮은 비율 2.5% -> 74%, 옷 jacket@0.20 맞는 박스 29 -> 54, 가방 handbag@0.25 12% -> 66%. 전체 표 `docs/eval/recall_improve_results.txt`
- 재현율 개선의 웹 사진 확인(40장): `run_web_recall.py`, `web_recall_analysis.py`, `web_recall_save.py`(새 박스 197건 채점). 가방 handbag@0.30은 두 곳에서 재현율 상승(웹 53 -> 89%, 정밀도 71 -> 57%), 책은 점수 0.20으로 재현율 34 -> 64%, 옷 jacket은 일부만 일반화. 표 `docs/eval/web_recall_results.txt`
- 양자화(int8 동적): `quantize_test.py`(fp32/int8 번갈아 실행), `quantize_eval.py`(영역 채점, 박스 일치도). 모델 689 -> 253MB, 질의당 3.10 -> 2.65초, 옷 정밀도 유지, 박스 82% 일치. `docs/eval/quantize_timing.json`
- 다른 모델(OWLv2): `run_owlv2.py`, `owl_eval.py`. 내 방 12장에서 책 정밀도 22 -> 72~83%, 덮은 비율 비슷, 사진당 8초(질의 6개). 표 `docs/eval/owlv2_results.txt`
- 해상도 대조: `run_dino_res.py`(DINO를 해상도 800으로), `owl_eval.py <결과파일>`. 해상도만 올려도 책 정밀도 19 -> 41%, OWLv2는 같은 해상도급에서 83%. 표 `docs/eval/dino800_results.txt`
- OWLv2의 웹 사진 확인(40장): `run_owlv2.py web`, `web_owl_analysis.py`, `web_owl_save.py`(새 박스 117건 채점). 책 정밀도 67 -> 92%, 옷 39 -> 56~82%, 가방은 비슷. 표 `docs/eval/web_owl_results.txt`
- 더 찾기: `src/detect_owl.py`, `src/findmore.py`(OWLv2로 기본 결과에 없는 박스를 찾아 `outputs/findmore_results.json`), 화면 체크 칸(`web/index.html`, `app.py`의 `?more=1`). 병/신발/상자의 웹 확인은 `web_owl_analysis.py 100000 rest`, `web_owl_save2.py`. OWLv2 양자화는 `quantize_owl.py`(점수가 쪼그라들어 재현율 감소)
- 두 모델 합의 신호: `consensus.py`(DINO와 OWLv2가 같은 위치에 낸 박스의 정밀도, 모델 실행 없음). DINO만 낸 박스는 정밀도 14~54%로 낮음(웹 옷 23%, 책 30%). `docs/eval/consensus_results.txt`
- 전체 합산 표: `headline.py`(내 방 12장, 옷/책/가방 합계: OWLv2 단독이 맞는 박스 148개 정밀도 81%, DINO 기본 32개 64%), 점수 보정 `calibration.py`(점수가 높을수록 정밀도 대체로 상승), OWLv2 이름 변형 `run_owl_names.py`, `owl_names_eval.py`(`book on a shelf`가 책장 영역 76% 덮음). 표는 `docs/eval/headline_results.txt`, `calibration_results.txt`, `owl_names_results.txt`
- 35장 검증과 모델 비교: `regions_rest.py`(나머지 23장의 정답 영역), `model_compare.py`(모델 x 이름 x 점수 기준 곡선, 12장에서 기준 선택 후 23장 검증, `/compare` 화면용 `outputs/compare_data.json` 생성). OWLv2 base가 검증 23장에서 정밀도 81.8%, 같은 덮은 비율에서는 OWLv2 large 86% > base 77% > DINO 52~55% > OmDet-Turbo 40%. 표 `docs/eval/model_compare_results.txt`, `headline_results_room35.txt`, `headline_results_rest23.txt`
- 다른 모델 계열: `run_other_models.py`(OmDet-Turbo는 사진당 2.6초지만 정밀도 낮음, MM-Grounding-DINO는 이 환경에서 박스가 깨져 `--force` 없이는 실행하지 않음), OWLv2 large는 `run_owlv2.py large`(입력 1008, 사진당 약 42초)
- OWLv2 선택 양자화: `quantize_owl_sel.py`, `quantize_sel_eval.py`. 머리를 fp32로 두어도 점수 쪼그라듦은 그대로, 점수 기준을 낮추면 fp32와 비슷(검증 전). 표 `docs/eval/owlv2_int8_selective_results.txt`
- 비교 화면: `python src\app.py` 후 `http://localhost:5000/compare` (읽기 전용, 판정 도구와 별개)
- 웹 40장에서 OWLv2 large와 OmDet-Turbo 확인: `web_models_analysis.py`(새 박스를 모음 이미지로 만들고 채점 후 표 출력), `web_models_save.py`, `web_models_save2.py`(새 박스 376건 채점 저장). 점수 기준을 맞추면 large와 base는 비슷(책 82% 대 80%), OmDet-Turbo가 가장 낮다. 표 `docs/eval/web_models_results.txt`, 채점 `docs/eval/precision_labels_web_models*.json`
