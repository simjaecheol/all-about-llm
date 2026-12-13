---
layout: default
title: Distillation & Synthetic Data
parent: 학습 & 추론 (Training & Reasoning)
nav_order: 5
---

# Knowledge Distillation & Synthetic Data

인터넷의 고품질 인간 텍스트가 한계에 다다름(Data Wall)에 따라, **거대 교사 모델(Teacher)의 지식을 소형 학생 모델(Student)로 압축하는 지식 증류**와 **AI가 고품질 학습 데이터를 스스로 생성·선별하는 합성 데이터 파이프라인**이 현대 모델 경량화와 성능 향상의 핵심 축이 되었습니다.

## 지식 증류 및 합성 데이터 파이프라인 흐름

```mermaid
flowchart LR
    SEED["고품질 Seed 프롬프트"] --> TEACHER["Teacher Model<br/>(대형 · 추론 특화)"]
    TEACHER -->|"사고 과정(CoT) + 응답 / Logits"| FILTER["검증 & 필터링<br/>(RLVR · LLM-as-a-Judge)"]
    FILTER -->|"정제된 합성 데이터셋"| STUDENT["Student Model<br/>(경량 · 저지연)"]
    STUDENT -->|"성능 피드백"| SEED
```

---

## 1. 지식 증류 (Knowledge Distillation)

대형 모델의 성능은 유지하면서 서빙 비용과 지연 시간(Latency)을 획기적으로 줄이는 모델 압축 기술입니다.

### 주요 증류 방식
1. **Response / CoT Distillation (블랙박스 증류)**
   - 교사 모델이 생성한 최종 답변뿐 아니라 **중간 사고 과정(Chain-of-Thought Trace)** 전체를 학생 모델에 SFT로 학습시킵니다.
   - 소형 모델(7B~32B급)이 대형 추론 모델의 논리 전개 패턴을 높은 비율로 흡수하는 가장 실용적인 방식입니다.
2. **Logit Distillation (화이트박스 증류)**
   - 정답 토큰 하나(Hard Label)가 아니라, 교사 모델이 출력한 전체 어휘 확률 분포(Soft Targets / Logits)를 KL Divergence로 모방하여 미세한 언어 뉘앙스까지 전수합니다.
3. **Feature / Hidden State Distillation**
   - 중간 Transformer 레이어의 표현(Hidden States)이나 Attention Map 자체를 정렬시켜 내부 표현력을 압축합니다.

> **가지치기(Pruning)와의 관계**: 가지치기는 기존 모델 내부에서 중요도가 낮은 뉴런·어텐션 헤드·레이어를 물리적으로 제거해 구조를 줄이는 기법이며, 실무에서는 **Pruning으로 뼈대를 줄인 뒤 Distillation으로 손실된 성능을 복구**하는 조합이 자주 쓰입니다.

---

## 2. 합성 데이터 (Synthetic Data) & RLAIF

- **Self-Instruct / Evol-Instruct**: 소수의 시드 예시에서 출발해 제약 조건을 추가하거나 난이도를 높여(Evolution) 다양한 고난도 문제-해답 쌍을 대량 생성합니다.
- **RLAIF (RL from AI Feedback)**: 사람 대신 고성능 모델이 응답을 비교·채점하거나 선호도 라벨을 생성해 대규모 정렬 데이터를 빠르게 구축합니다.
- **Self-Rewarding Loop**: 모델이 답변 생성과 품질 평가(Judge)를 동시에 수행하며 스스로 우수한 샘플만 골라 다음 세대 학습에 재투입합니다.

---

## 3. 실무 주의사항

1. **Model Collapse (모델 붕괴)**: 합성 데이터만으로 세대를 거듭해 학습하면 분포의 꼬리(다양성·희귀 지식)가 사라지고 표현이 단조로워집니다. 반드시 일정 비율의 **검증된 인간 원본 데이터(Real Seed Data)**를 혼합해야 합니다.
2. **환각 전파 (Hallucination Propagation)**: 교사 모델의 오류나 편향이 학생 모델에 그대로 복제되므로, 코드 실행·정답 검증(RLVR) 등 객관적 필터링 게이트를 반드시 거쳐야 합니다.
