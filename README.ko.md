<div align="center">
<h1>National Park Change Detection</h1>
<h4>전·후 위성 영상에서 증축과 벌목 찾기</h4>

<sub>Team 태양</sub>

<h3>🏆 주제 3 대상 (1위)<br/>2026 국립공원 위성 모니터링 AI 챌린지</h3>

[![Challenge](https://img.shields.io/badge/AIFactory-Challenge-1f6feb.svg)](https://aifactory.space/ko/competitions/9306)
[![Video](https://img.shields.io/badge/YouTube-1st_Place_Solution-ff0000.svg)](https://www.youtube.com/watch?v=D5Rg_QvVzro)
[![English](https://img.shields.io/badge/README-English-6b7280.svg)](README.md)

</div>

<p align="center">
  <a href="https://www.youtube.com/watch?v=D5Rg_QvVzro"><img src="https://img.youtube.com/vi/D5Rg_QvVzro/maxresdefault.jpg" width="92%" alt="1st place solution video"></a>
  <br>
  <sub>이미지를 누르면 AIFactory 공식 채널의 1위 솔루션 영상으로 이동합니다</sub>
</p>

같은 지점을 다른 날짜에 찍은 위성 영상 두 장(256x256)에서 **증축**과 **벌목** 영역을 폴리곤으로 찾는 코드입니다.
2026 국립공원 위성 모니터링 AI 챌린지 주제 3의 대상 수상작을 코드 설명서를 바탕으로 다시 구현했습니다.

> 원본이 아니라 재구성본입니다. 설명서에 없는 값은 추정했고, 각 파일 첫머리에 `[원문 그대로]`와 `[추정]`으로 구분해 두었습니다.
> 가중치와 데이터는 들어 있지 않습니다.

## 결과

| 항목 | 값 |
|---|---|
| 최종 제출 | 2026-10-02 |
| Public 점수 | **0.6858** |
| Private 순위 | **1위 (대상)** |

대회에 제출한 원본의 기록이며, 이 저장소의 재구현 코드로 측정한 점수가 아닙니다.

## 구조

<p align="center"><img src="assets/architecture.svg" width="100%" alt="모델 구조"></p>

| 모델 | 인코더 | 역할 |
|---|---|---|
| m0 | EfficientNetV2-S | 증축 기본 |
| m1 | ConvNeXt-T | 증축·벌목 기본 |
| m2 | ConvNeXt-T | 벌목 특화 (m1에서 이어서 학습) |
| m3 | ResNet18 | 증축 보완 |
| m4 | DINOv2 ViT-S/14 (동결) | 증축 보완 |
| m5 | EfficientNetV2-S | 프랑스 b-FLAIR 적응 (m0에서 이어서 학습) |

## 학습

<p align="center"><img src="assets/training.svg" width="100%" alt="학습 단계"></p>

## 구현 상태

- 완료: 채점기, 데이터 로더와 증강, 모델 6종, 손실, 학습, 앙상블 채점, ROI·지붕 학습 조각 생성
- 코드만 있음: SAM3 지붕 보정 (학습된 분류기가 없어 전체 연결은 시험하지 못함)
- 없음: ROI 분류기·지붕 보조망·SAM3 특징 분류기의 학습 스크립트, 한국 합성 데이터 생성 코드, 최종 추론 노트북

## 실행

```bash
pip install -r requirements.txt
python scripts/score.py --selftest
```

```bash
export NPS_TIMM_DIR=/path/to/timm   # contains <timm tag>/model.safetensors

# Stage 1
for m in m0 m1 m3 m4; do
  python src/train.py --preset $m --pretrained --device cuda:0 --out experiments/$m
done

# Stage 2
python src/train.py --preset m2 --init experiments/m1/best.pt --device cuda:0 --out experiments/m2
python src/train.py --preset m5 --init experiments/m0/best.pt --device cuda:0 --out experiments/m5

# Score the six-model ensemble
python scripts/eval_ensemble.py --runs experiments --out experiments/ensemble --tta
```

학습 시간을 정해두려면 `--hours`, 끊긴 학습을 이으려면 `--resume`을 씁니다.
GPU를 빌려 쓸 때는 `deploy/server.env.example`을 `server.env`로 복사해 채우고 `bash deploy/go.sh all`을 실행합니다.

## 데이터

직접 받아야 하며, 각 데이터의 이용 조건을 따라야 합니다.

- LINZ (뉴질랜드), ValaisCD (스위스), b-FLAIR (프랑스)
- AI Hub 491, 71363: 재배포할 수 없고, 국외 반출에는 별도 합의가 필요합니다. 한국 합성 데이터도 71363으로 만든 것이라 공개하지 않습니다.

## 핵심 인사이트

아래 수치는 원본 개발 과정에서 측정한 값입니다.

### 1. 실제 라벨보다 도메인이 맞는 검증셋이 순위를 잘 예측했다

한국 국립공원 위성 영상 13,612쌍에서 실제 증축·벌목이 한 건도 없어, 무변화 쌍에 합성 변화를 넣어 검증셋을 만들었습니다.

| 검증셋 | 리더보드와의 순위상관 (Spearman) |
|---|---|
| 뉴질랜드 실제 변화 | -0.40 |
| 한국 위성 영상 + 합성 변화 (v4) | **+0.75** |

합성 흔적만 보고 맞히는 것을 막으려고 검증셋은 학습용과 다른 생성기와 건물 조각으로 만들었습니다. 후 영상만 본 분류기의 AUC를 0.679에서 0.602로 낮춰 지름길 학습 여지를 줄였습니다.

### 2. 병목은 경계 품질이 아니라 작은 변화의 탐지였다

| 증축 면적 (px²) | 20~50 | 50~100 | 100~300 | 300~1000 | 1000 이상 |
|---|---|---|---|---|---|
| 탐지율 | 0.16 | 0.21 | 0.46 | 0.68 | 0.87 |

주변 배경 대비 변화량의 중앙값도 학습 2.259, 검증 1.297로 검증 쪽 신호가 약했습니다. RGB 차이만으로는 구분하기 어려워 건물의 형태와 의미 특징을 함께 썼습니다.

### 3. 후보 생성과 변화 판정을 분리했다

후 영상에서 찾은 지붕 후보는 대부분 원래 있던 건물입니다(학습 후보 중 양성 1,330개, 음성 13,869개). 그래서 SAM3로 후보를 넓게 찾고, 전·후 특징을 비교하는 분류기로 실제 증축만 남겼습니다. 새 분류기만 쓰면 검출과 오탐이 함께 늘어, 기존 분류기와 모두 동의한 후보만 채택했습니다.

| 증축 후보 판정 | 한국 124쌍 점수 | TP / FP | 프랑스 421쌍 점수 | TP / FP |
|---|---|---|---|---|
| 기존 변화 후보 | 0.6652 | 31 / 21 | 0.8914 | 300 / 16 |
| 새 분류기 단독 | 0.6883 | 34 / 25 | 0.8885 | 301 / 21 |
| **두 분류기 합의 (최종)** | **0.6820** | **32 / 21** | **0.8966** | **301 / 16** |

한국 점수만 보면 단독 방식이 높지만, 두 지역에서 오탐을 늘리지 않은 합의 방식을 골랐습니다.

### 4. 시간 방향을 손실로 학습시켰다

철거나 단순한 외관 차이를 증축으로 보지 않도록, 후보 분류기에 같은 시점 쌍과 전·후를 뒤집은 양성 쌍을 음성으로 넣었습니다.

```
L = BCE(정방향, 라벨) + 0.5 · BCE(같은 시점, 0) + 0.5 · BCE(양성의 역방향, 0)
```

### 5. 라벨이 없는 것과 변화가 없는 것을 구분했다

벌목 라벨을 믿을 수 있는 타일은 31,519쌍 중 16,715쌍뿐입니다. 나머지를 음성으로 학습하면 벌목 성능이 무너지므로, 클래스별 라벨 유효 여부와 화소별 유효영역으로 손실을 가렸습니다.

## 한계

- 실제 한국 증축·벌목 라벨이 적어 합성 변화와 해외 데이터에 의존합니다.
- 모델 6개와 8방향 TTA, 단계별 후보 검증으로 추론 비용이 큽니다. 지식 증류와 선택적 후보 처리로 줄일 여지가 있습니다.
