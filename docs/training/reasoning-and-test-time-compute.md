---
layout: default
title: Reasoning & Test-time Compute
parent: 학습 & 추론 (Training & Reasoning)
nav_order: 4
---

# Reasoning & Test-time Compute Scaling

전통적인 LLM이 저장된 지식을 즉각 인출하는 **"답변 기억(System 1)"** 패러다임이었다면, 현대 추론 모델은 문제 해결 과정을 단계적으로 전개하고 스스로 검증하는 **"숙고형 사고(System 2)"**로 진화했습니다.

## 학습 시점 vs 추론 시점 스케일링 흐름

```mermaid
flowchart LR
    subgraph Train["학습 시점 (Reasoning RL)"]
        Q1["문제 입력"] --> COT["긴 사고 사슬(CoT) 탐색"]
        COT --> VER["검증기 (RLVR / PRM)<br/>수학 정답 · 코드 테스트"]
        VER -- "보상 신호 (GRPO)" --> COT
    end

    subgraph Test["추론 시점 (Test-time Compute)"]
        Q2["복잡한 질문"] --> EXP["사고 토큰 확장<br/>(Thinking Budget)"]
        EXP --> SEARCH["다중 경로 탐색 / 자가 교정<br/>(Self-Consistency · ToT · MCTS)"]
        SEARCH --> ANS["검증된 최종 답변"]
    end

    Train --> Test
```

---

## 1. System 1 vs System 2 사고

| 구분 | System 1 (직관적 생성) | System 2 (숙고형 추론) |
| :--- | :--- | :--- |
| **작동 방식** | 입력 즉시 최종 답변 토큰 생성 | 내부 사고 과정(`<think>`) 전개 후 검증·수정하여 답변 |
| **연산 배분** | 모든 질문에 유사한 고정 연산 | 난이도에 비례해 **추론 시간 연산량(Test-time Compute)** 동적 확장 |
| **강점 영역** | 요약, 번역, 단순 질의응답 | 수학 증명, 알고리즘 코딩, 복합 디버깅, 다단계 계획 |

---

## 2. 과정 중심 학습 메커니즘 (Reasoning Training)

최종 정답 여부(Outcome)만 보상하면 우연히 맞춘 잘못된 논리(Hallucination)를 걸러내지 못합니다. 현대 추론 학습은 **사고 과정의 타당성**을 직접 강화합니다.

1. **RLVR (RL with Verifiable Rewards)**
   - 수학 최종 답안 일치 여부, 단위 테스트(Unit Test) 통과 여부 등 **객관적·결정론적으로 검증 가능한 보상**만으로 대규모 강화학습(주로 GRPO)을 수행합니다.
   - 사람이 사고 과정을 일일이 라벨링하지 않아도 모델 스스로 **검증(Verification), 되돌아가기(Backtracking), 가설 분기** 같은 추론 행동이 창발합니다.
2. **PRM (Process Reward Model) vs ORM (Outcome Reward Model)**
   - **ORM**: 최종 결과에만 점수 부여.
   - **PRM**: 추론 체인의 **각 중간 단계(Step)**마다 논리적 정합성을 채점하여, 잘못된 분기를 조기에 차단합니다.

---

## 3. 추론 시점 탐색 및 사고 기법 (Test-time Scaling)

모델 가중치를 바꾸지 않고도, 추론 시점에 연산량을 더 투입해 정확도를 높이는 대표 패턴입니다.

- **Chain-of-Thought (CoT)**: 문제를 작은 논리 단계로 분해해 중간 상태를 컨텍스트에 명시적으로 기록.
- **Self-Consistency (다수결 앙상블)**: 동일한 질문에 대해 여러 개의 독립적인 CoT 경로를 샘플링한 뒤, 가장 일관되게 도출된 최종 답안을 채택.
- **Tree of Thoughts (ToT) & MCTS**: 선형 사고를 넘어 여러 후보 가설을 트리 구조로 분기 탐색하고, 유망하지 않은 가지는 가지치기(Pruning)하거나 이전 노드로 되돌아가(Backtracking) 최적 경로를 탐색.
- **Self-Correction (자가 수정)**: 생성한 코드나 논리를 실행·검토(Observation)한 뒤 오류를 스스로 발견하고 수정 루프를 반복.

---

## 4. 트레이드오프와 실무 적용 기준

- **지연 시간과 토큰 비용**: Thinking Token이 수천~수만 토큰까지 늘어날 수 있으므로, 단순 분류·추출 작업에는 System 1 모델을, 고난도 설계·코드 검증·에이전트 계획 수립에만 Reasoning 모델을 라우팅하는 **하이브리드 라우팅**이 효과적입니다.
