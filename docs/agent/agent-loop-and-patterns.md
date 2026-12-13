---
layout: default
title: Agent Loop & 설계 패턴
parent: 에이전트 & 프로토콜 (Agent)
nav_order: 1
---

# Agent Loop & 설계 패턴 (Agent Architecture & Agentic Patterns)

**AI Agent**가 작업을 수행하는 '개체'라면, **Agentic AI**는 한 번의 프롬프트 응답으로 끝내지 않고 **추론 → 실행 → 관찰 → 반성**의 반복 루프를 통해 목표를 자율적으로 달성하는 '시스템 패러다임'입니다.

## 핵심 Agentic Loop (ReAct & 자가 교정)

```mermaid
flowchart LR
    GOAL["목표 / 사용자 요청"] --> THINK["1. Thought & Plan<br/>(문제 분해 · 다음 행동 결정)"]
    THINK --> ACT["2. Action<br/>(Tool Call / 코드 실행)"]
    ACT --> OBS["3. Observation<br/>(환경 피드백 · 결과 관찰)"]
    OBS --> REFLECT{"4. Reflection & 평가<br/>목표 달성 여부?"}
    REFLECT -->|"미달성 / 오류 → 계획 수정"| THINK
    REFLECT -->|"목표 달성"| DONE["최종 응답 반환"]
```

---

## 1. 에이전트의 4대 핵심 구성 요소 (Core Pillars)

1. **Planning (계획 및 추론)**: 복잡한 목표를 하위 태스크로 분해(Task Decomposition)하고, 실행 중 환경 변화나 오류에 맞춰 계획을 동적으로 수정(Re-planning)합니다.
2. **Memory (기억)**: 단기 작업 컨텍스트(Working Memory)와 세션을 넘어 유지되는 장기 기억(Episodic/Semantic Memory)으로 상태 일관성을 유지합니다. ([메모리 상세](./memory.md))
3. **Tools (도구)**: 검색, DB 쿼리, 코드 인터프리터, 외부 API 등을 호출해 모델의 정적 지식 한계를 돌파합니다. ([Tool Call & MCP](./tool-call-and-mcp.md))
4. **Action & Sandbox (실행 환경)**: 실제 세계나 격리된 샌드박스에서 명령을 실행하고 결과를 관찰(Observation)합니다.

---

## 2. 자율성의 단계 (Degrees of Autonomy)

| 단계 | 형태 | 특징 |
| :---: | :--- | :--- |
| **Lv 1** | 단순 LLM 호출 | 고정 프롬프트에 대한 단발성 텍스트 생성 |
| **Lv 2** | Router / 결정적 워크플로우 | 코드가 정한 분기·파이프라인 안에서 LLM이 특정 노드만 처리 |
| **Lv 3** | Tool-Using Agent | LLM이 어떤 도구를 언제 호출할지 스스로 선택하며 루프 실행 |
| **Lv 4** | Autonomous / Multi-Agent | 장기 계획을 세우고 오류를 자가 교정하며 여러 전문 에이전트와 협업 |

> **실무 원칙**: 항상 더 높은 자율성이 좋은 것은 아닙니다. 예측 가능성과 비용 효율을 위해 **요구사항을 만족하는 가장 단순한 워크플로우 수준**에서 시작하고 필요할 때만 자율성을 높입니다.

---

## 3. 4대 핵심 에이전틱 설계 패턴

### ① Reflection (반성 / Generator-Critic)
- 초안을 생성(Generator)한 뒤, 검증 관점의 프롬프트나 테스트 실행기(Critic)가 오류를 비평하고 수정안을 피드백해 반복 개선합니다. 코드 생성·문서 작성 품질을 크게 끌어올립니다.

### ② Tool Use (도구 활용)
- 모델이 자체 지식만으로 추측하지 않고, 계산·검색·API 호출이 필요한 순간을 감지해 정확한 도구를 선택하고 결과를 근거로 추론합니다.

### ③ Planning & Execution (계획-실행 분리)
- 상위 Planner가 전체 단계별 체크리스트를 수립하고, 하위 Executor가 각 단계를 실행한 뒤 실패 시 Re-planner가 경로를 수정합니다.

### ④ Multi-Agent Collaboration (다중 에이전트 협업)
- 리서처, 코더, 리뷰어 등 역할이 분리된 전문 에이전트가 각자의 독립 컨텍스트에서 일하고 결과만 교환합니다. ([멀티 에이전트 상세](./multi-agent.md))

---

## 4. 루프 설계 시 필수 안전장치

- **종료 조건 (Stopping Criteria)**: 무한 루프와 토큰 폭주를 막기 위해 최대 턴 수(`max_steps`), 타임아웃, 비용 상한을 반드시 설정합니다.
- **오류 복구 (Error Recovery)**: 도구 호출 실패 시 에러 메시지를 Observation으로 되돌려 에이전트가 파라미터를 고쳐 재시도(Self-Correction)할 수 있게 설계합니다.
- **인간 승인 게이트 (HITL)**: 결제, 배포, 파일 삭제 같은 비가역적 액션 전에는 반드시 사용자 승인 단계를 둡니다.
