---
layout: default
title: Alignment & 강화학습
parent: 학습 & 추론 (Training & Reasoning)
nav_order: 3
---

# Post-Training Alignment & 강화학습

SFT를 마친 모델은 지시를 따르지만, 여전히 유해하거나 사실과 다르거나 사람이 선호하지 않는 스타일로 답할 수 있습니다. **정렬(Alignment)**은 모델의 출력 분포를 인간의 선호도(유용성, 정직성, 무해성)와 객관적 목표에 맞추는 핵심 Post-Training 단계입니다.

## Alignment 패러다임의 진화 흐름

```mermaid
flowchart TD
    subgraph Classic["1세대: RLHF (PPO)"]
        P1["프롬프트"] --> M1["Policy Model"] --> R1["응답 생성"]
        R1 --> RM["Reward Model<br/>(별도 학습)"]
        R1 --> REF1["Reference Model<br/>(KL 페널티)"]
        RM --> PPO["PPO 정책 업데이트<br/>(+ Critic Model 필요)"]
        REF1 --> PPO
    end

    subgraph Direct["2세대: 직접 선호 최적화 (DPO / KTO / ORPO)"]
        P2["(프롬프트, 선호 응답 y⁺, 비선호 응답 y⁻)"] --> LOSS["보상 모델 없이<br/>로그 확률 차이 직접 최적화"]
        LOSS --> M2["Aligned Model"]
    end

    subgraph Group["3세대: 그룹 상대 강화학습 (GRPO)"]
        P3["프롬프트"] --> G["그룹 응답 N개 샘플링<br/>{o₁, o₂, ..., oₙ}"]
        G --> V["검증 보상 r₁..rₙ<br/>(정답/테스트 통과 여부)"]
        V --> ADV["그룹 내 상대 이점 계산<br/>Aᵢ = (rᵢ - mean) / std"]
        ADV --> M3["Critic 없이 정책 직접 업데이트"]
    end
```

---

## 1. 전통적 RLHF (PPO 기반)

LLM을 강화학습 환경의 **Policy(정책)**로 보고, 토큰 생성 시퀀스를 하나의 **Episode(에피소드)**로 모델링합니다.

1. **선호도 데이터 수집**: 같은 프롬프트에 대한 여러 응답 중 사람이 더 나은 응답을 선택.
2. **보상 모델(Reward Model) 학습**: 인간 선호도를 점수화하는 별도 모델 학습.
3. **PPO 최적화**: 보상 점수를 높이되, Reference Model에서 너무 멀어져 언어가 망가지지 않도록 **KL Divergence 페널티**를 함께 부여.
- **한계**: Policy, Reference, Reward, Critic 등 **4개 모델을 동시에 메모리에 올려야** 해 구현이 복잡하고 학습이 불안정합니다.

---

## 2. 현대 정렬 기법 (RL-Free & 효율적 RL)

### DPO (Direct Preference Optimization)
- 별도의 Reward Model과 강화학습 루프를 제거하고, 닫힌 형태(Closed-form)의 분류 손실로 **선호 응답($y^+$)의 확률은 높이고 비선호 응답($y^-$)의 확률은 낮추는** 방식입니다.
- **Online DPO**: 고정 데이터셋 대신 학습 중인 모델이 실시간으로 생성한 답변을 평가해 반영함으로써 분포 괴리(Distribution Shift)를 방지합니다.

### KTO (Kahneman-Tversky Optimization)
- 비교 쌍$(y^+, y^-)$이 필요 없이, 실제 서비스 로그의 **단일 피드백(좋아요/싫어요)**만으로 정렬 학습이 가능한 경제적 알고리즘입니다.

### ORPO & SimPO
- **ORPO**: SFT와 선호도 정렬을 단일 단계로 통합하고 Reference Model을 제거해 메모리를 대폭 절약합니다.
- **SimPO**: 응답 길이로 정규화된 평균 로그 확률을 보상으로 사용해, 모델이 무의미하게 길게 답하는 **길이 편향(Verbosity Bias)**을 억제합니다.

### GRPO (Group Relative Policy Optimization)
- DeepSeek 계열에서 표준화한 알고리즘으로, **비싼 Critic(Value) 모델을 완전히 제거**합니다.
- 하나의 질문에 대해 그룹 크기 $G$개의 응답을 생성하고, 각 응답의 보상을 그룹 평균·표준편차로 정규화해 상대적 이점(Advantage)을 계산합니다. 수학·코딩 같은 추론 강화학습(RLVR)에 특히 강력합니다.

---

## 3. 정렬 알고리즘 비교

| 항목 | PPO (RLHF) | DPO | KTO | ORPO | GRPO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **별도 보상 모델** | 필요 | 불필요 | 불필요 | 불필요 | 규칙/검증기 또는 RM |
| **Critic 모델** | 필요 | 불필요 | 불필요 | 불필요 | **불필요** |
| **데이터 형태** | 선호 쌍 | 선호 쌍 | **단일 라벨** | 선호 쌍 | 프롬프트 + 검증기 |
| **메모리 효율** | 낮음 | 보통 | 높음 | **매우 높음** | 높음 |
| **주력 용도** | 범용 정렬 | 대화/스타일 정렬 | 서비스 로그 활용 | 경량 통합 튜닝 | **추론(Reasoning) RL** |
