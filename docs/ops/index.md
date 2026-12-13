---
layout: default
title: 평가·관측·보안 (Ops & Safety)
has_children: true
nav_order: 70
---

# 평가·관측·보안 (Evaluation, Observability & Safety)

LLM·에이전트 시스템이 PoC를 넘어 실제 프로덕션에서 신뢰성 있게 동작하려면 **정량적 평가(Evaluation & Harness), 실행 흐름 추적(Observability), 그리고 권한·격리 방어 체계(Security & Sandbox)**가 하나의 피드백 루프로 연결되어야 합니다.

## 프로덕션 AI 운영·안전 피드백 루프

```mermaid
flowchart LR
    REQ["사용자 요청"] --> GUARD["1. 입력 Guardrails<br/>(Prompt Injection 차단)"]
    GUARD --> RUN["2. LLM / Agent 실행<br/>(Execution Sandbox 격리)"]
    RUN --> OUTG["3. 출력 Guardrails & HITL<br/>(민감정보 · 고위험 액션 승인)"]
    OUTG --> RES["사용자 응답"]

    RUN -.->|"Trace / Span / TTFT · KV Cache"| OBS["4. Observability<br/>(추적 · 비용 · 지연 모니터링)"]
    OBS -.->|"실패 케이스 데이터셋 축적"| EVAL["5. Evaluation & Harness<br/>(LLM-as-a-Judge · 회귀 테스트)"]
    EVAL -.->|"프롬프트 · 모델 · 스킬 개선"| RUN
```

## 학습 모듈

1. **[평가 & Agent Harness](./evaluation-and-harness.md)** — 현대 벤치마크, LLM-as-a-Judge 채점 원리, 에이전트 하네스 실행·평가 지표(`Success Rate`, `Pass@k`)
2. **[관측성 & Trace Flow (Observability)](./observability.md)** — 에이전트 Trace/Span 계층 추적과 서빙 핵심 지표(TTFT, TPOT, KV Cache, Cache Hit Rate)
3. **[AI 보안 & 실행 샌드박스 (Security)](./security-and-sandbox.md)** — Direct/Indirect Prompt Injection, Confused Deputy 위협과 Zero-Trust 방어(Guardrails, HITL, E2B/Docker/WASM 샌드박스)
