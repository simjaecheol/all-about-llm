---
layout: default
title: 평가 & Agent Harness
parent: 평가·관측·보안 (Ops & Safety)
nav_order: 1
---

# LLM 평가 & Agent Harness

확률적으로 동작하는 LLM과 다단계 도구 호출을 수행하는 에이전트는 전통적인 단위 테스트만으로 품질을 검증할 수 없습니다. **현대 프론티어 벤치마크, LLM-as-a-Judge 자동 채점, 그리고 격리된 반복 검증 환경인 Agent Harness**가 품질 보증의 표준 파이프라인을 이룹니다.

## Agent Harness 자동 평가 흐름

```mermaid
flowchart LR
    DS["테스트 데이터셋<br/>(입력 + 기대 결과/테스트)"] --> HARNESS["Agent Harness<br/>(프롬프트 · 도구 스키마 · 루프 제어)"]
    HARNESS <--> SB["초기화된 샌드박스<br/>(매 테스트 State Reset)"]
    HARNESS -->|"실행 궤적(Trajectory) + 최종 결과"| SCORE{"채점기 (Evaluator)"}
    SCORE -->|"정답 명확 (코드/SQL)"| DET["결정론적 검증<br/>(Unit Test · Pass@k)"]
    SCORE -->|"정성/복합 응답"| JUDGE["LLM-as-a-Judge<br/>(루브릭 채점 · 쌍대 비교)"]
    DET --> REP["지표 리포트 & 회귀 방지 (CI)"]
    JUDGE --> REP
```

---

## 1. 평가 방법론 3계층

| 방식 | 원리 | 강점 | 한계 |
| :--- | :--- | :--- | :--- |
| **결정론적 검증** *(Deterministic / Code)* | 정답 일치, 단위 테스트 통과, JSON 스키마 검증 | 100% 객관적·재현 가능, 저비용 | 개방형 텍스트·요약·대화 품질 측정 불가 |
| **LLM-as-a-Judge** | 더 강력한 판사 모델이 명확한 채점 루브릭(Rubric)으로 점수·근거 산출 또는 쌍대 비교(Pairwise) | 대규모 자동 평가 가능, RAG 충실도·유용성 포착 | 길이 편향(Verbosity), 위치 편향, 자기계열 편향 주의 |
| **인간 평가 (Human Eval)** | 도메인 전문가 블라인드 평가 / 골드셋 검증 | 최종 신뢰도 기준(Ground Truth) | 느리고 비싸 대규모 반복 CI에 부적합 |

> **LLM-as-a-Judge 신뢰도 확보 팁**: ① 채점 전 근거를 먼저 쓰도록 구조화 출력(JSON) 강제, ② 피평가 모델과 다른 계열의 판사 모델(또는 앙상블) 사용, ③ 소량의 인간 채점 골드셋으로 판사 모델의 드리프트(메타 평가)를 주기적으로 검증합니다.

---

## 2. 현대 벤치마크의 변화

과거 GLUE·MMLU 같은 정적 객관식 벤치마크가 포화 상태에 이르면서, 데이터 오염을 방지하고 실제 문제 해결력을 측정하는 벤치마크가 표준이 되었습니다.

- **소프트웨어 엔지니어링**: `SWE-bench Verified / Pro` (실제 GitHub 이슈 해결 및 테스트 통과율), `LiveCodeBench` (실시간 신규 문제로 오염 차단)
- **고난도 추론**: `GPQA Diamond` (박사급 과학 문항), `FrontierMath`, `Humanity's Last Exam`
- **도구·에이전트 실행**: `BFCL` (함수 호출 정확도), `WebArena` / `Tau-Bench` (실제 환경 상호작용)
- **실전 사용자 선호**: `Chatbot Arena` / `Arena Hard` (블라인드 쌍대 비교 Elo 레이팅)

---

## 3. Agent Harness 구성 요소와 핵심 지표

**Agent Harness**는 모델이 동일한 조건에서 반복 테스트될 수 있게 **System Prompt · Tool Schema · Environment Sandbox(State Reset) · Loop Control(Max Turns / Tracing)**을 하나로 묶은 실행·평가 프레임워크입니다.

| 카테고리 | 핵심 지표 | 측정 의미 |
| :--- | :--- | :--- |
| **목표 달성** | Task Success Rate (SR) | 최종 과업 완수 여부 |
| **통계적 신뢰성** | `Pass@k` / `Pass^k` | $k$번 시도 중 1회 성공 확률(`Pass@k`) vs $k$번 연속 안정 성공 확률(`Pass^k`) |
| **효율성** | Token Usage, Turns, Latency | 과업 1건당 비용과 사용자 체감 속도 |
| **도구 정확도** | Tool Selection & Argument Acc | 올바른 도구·인자·순서로 호출했는가 |
| **자가 복구** | Error Recovery Rate | 도구 실행 오류 시 스스로 원인을 고쳐 회복했는가 |
