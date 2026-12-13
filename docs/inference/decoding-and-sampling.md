---
layout: default
title: Decoding & Sampling
parent: 추론 & 최적화 (Inference & Optimization)
nav_order: 1
---

# Decoding & Sampling (토큰 선택과 파라미터 원리)

LLM은 매 스텝마다 어휘 전체(수만~십수만 개 토큰)에 대한 점수(**Logits**)를 계산합니다. 이 Logits를 확률 분포로 변환하고 최종 토큰 하나를 고르는 과정이 **Decoding & Sampling**입니다.

## 토큰 선택 변환 파이프라인

```mermaid
flowchart LR
    L["Raw Logits<br/>(어휘 전체 점수)"] --> PEN["1. Penalty 적용<br/>(Frequency / Presence)"]
    PEN --> TEMP["2. Temperature 스케일링<br/>(zᵢ / T → Softmax)"]
    TEMP --> FILTER["3. 후보군 절단<br/>(Top-k · Top-p · Min-p)"]
    FILTER --> PICK["4. 최종 토큰 선택<br/>(Argmax 또는 확률 샘플링)"]
```

---

## 1. 결정론적 디코딩 (Deterministic Decoding)

같은 입력에 대해 항상 일관된 결과를 얻고자 할 때 사용합니다.

- **Greedy Search**: 매 스텝 확률이 가장 높은 토큰 1개($\arg\max P(w_t)$)만 선택합니다. 가장 빠르지만 국소 최적해에 빠져 문장이 단조롭거나 반복될 수 있습니다.
- **Beam Search**: 상위 $B$개의 후보 시퀀스(Beam)를 동시에 유지하며 전체 시퀀스 누적 확률이 최대인 경로를 탐색합니다. 번역·요약처럼 정확성이 중요한 작업에 적합합니다.
- **Contrastive Search**: 확률이 높으면서도 이전 문맥 토큰들과 표현 유사도가 너무 높지 않은 토큰을 선택해 반복 문제를 줄입니다.

---

## 2. 확률적 샘플링 & 핵심 파라미터 (Stochastic Sampling)

자연스럽고 창의적인 텍스트를 생성하기 위해 분포를 변형한 뒤 확률적으로 토큰을 추출합니다.

### Temperature ($T$)
- Softmax 계산 전 Logit을 $T$로 나눕니다: $P(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$.
- **$T \to 0$ (낮음, 예: 0.0~0.3)**: 확률 분포가 날카로워져 1위 토큰 선택 확률이 극대화됨 → 코드 생성, 사실 추출, JSON 출력에 적합.
- **$T = 1.0$**: 모델이 학습한 원래 분포 그대로 유지.
- **$T > 1.0$ (높음)**: 분포가 평탄해져 희귀 토큰도 선택 가능 → 브레인스토밍, 창작에 적합 (너무 높으면 문맥 붕괴).

### 후보군 절단 파라미터 (Truncation)
- **Top-k**: 확률 상위 $k$개 토큰만 남기고 나머지 확률을 0으로 제거. 분포가 뾰족할 때도 불필요한 하위 토큰을 포함할 수 있음.
- **Top-p (Nucleus Sampling)**: 확률이 높은 순으로 누적 합이 $p$(예: 0.9)에 도달하는 최소 집합만 유지. 모델 확신도에 따라 후보 개수가 동적으로 변해 Top-k보다 자연스러움.
- **Min-p**: 최상위 토큰 확률 $p_{\max}$에 비례하는 임계값($p_{\text{base}} \times p_{\max}$) 미만 토큰을 제거. 높은 Temperature에서도 엉뚱한 토큰이 튀어나오는 현상을 효과적으로 억제.

### 반복 제어 파라미터 (Penalties)
- **Frequency Penalty**: 이미 등장한 **횟수에 비례해** 해당 토큰의 Logit을 감점 (동일 단어 반복 억제).
- **Presence Penalty**: 등장 횟수와 무관하게 **한 번이라도 등장한 토큰**에 일괄 감점 (새로운 주제 전환 유도).

---

## 3. 실무 설정 가이드

| 작업 유형 | Temperature | Top-p | 특징 |
| :--- | :---: | :---: | :--- |
| **코드 생성 / JSON 추출 / 수학** | `0.0 ~ 0.2` | `0.9 ~ 1.0` | 정확성·재현성 최우선 |
| **일반 질의응답 / RAG 답변** | `0.3 ~ 0.5` | `0.9` | 사실 기반이면서 자연스러운 문장 |
| **마케팅 카피 / 브레인스토밍** | `0.7 ~ 1.0` | `0.95` | 다양한 표현과 창의성 유도 |
