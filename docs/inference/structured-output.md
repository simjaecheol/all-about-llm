---
layout: default
title: 구조적 출력 (Structured Output)
parent: 추론 & 최적화 (Inference & Optimization)
nav_order: 5
---

# 구조적 출력 및 제약된 생성 (Structured Output & Constrained Decoding)

LLM이 자유 텍스트 대신 **JSON, SQL, 특정 문법(CFG) 등 사전에 정의된 스키마를 100% 준수하는 데이터**를 생성하도록 토큰 선택 단계에서 제어하는 기술입니다. 에이전트의 Tool Call, API 연동, 데이터 추출의 신뢰성을 결정짓는 핵심 메커니즘입니다.

## FSM 기반 토큰 마스킹 작동 흐름

```mermaid
flowchart LR
    SCHEMA["JSON Schema / Regex / CFG"] --> FSM["유한 상태 머신(FSM)<br/>컴파일"]
    LOGITS["LLM Raw Logits<br/>(어휘 전체 점수)"] --> MASK["허용되지 않은 토큰<br/>Logit = -∞ 마스킹"]
    FSM -->|"현재 상태에서 유효한 토큰 집합"| MASK
    MASK --> SAMPLE["유효 토큰 중에서만 샘플링"]
    SAMPLE -->|"선택된 토큰으로 상태 전이"| FSM
    SAMPLE --> OUT["100% 스키마 준수 출력"]
```

---

## 1. 구현 수준별 접근 방식

### ① 프롬프트 기반 (Prompt-based)
- 시스템 프롬프트나 Few-shot 예시로 형식을 지시하는 방식.
- 구현은 간단하지만 복잡한 중첩 스키마에서 파싱 에러나 마크다운 펜스 혼입이 빈번하게 발생합니다.

### ② 추론 엔진 수준 제약 (Constrained Decoding)
- 추론 엔진(vLLM, SGLang, llama.cpp, Outlines 등)이 다음 토큰을 샘플링하기 직전에 **문법에 맞지 않는 토큰의 확률을 0(`-∞`)으로 마스킹**합니다.
- **FSM (Finite State Machine)**: JSON Schema·정규표현식을 상태 머신으로 컴파일해 토큰 단위 검증.
- **CFG (Context-Free Grammar)**: 재귀적 중첩 구조나 프로그래밍 언어 문법(BNF)까지 엄격하게 강제.
- **장점**: 문법 오류 0%를 보장하며, 고정 키 문자열(`"name": "`)처럼 후보가 1개뿐인 구간은 모델 Forward Pass를 건너뛰어(Jump-Forward Decoding) 오히려 속도가 빨라지기도 합니다.

### ③ 관리형 API 기능 (Managed Structured Outputs)
- 주요 모델 API가 제공하는 JSON Schema 강제 기능으로, 서버 측 Constrained Decoding과 전용 학습을 결합해 높은 신뢰도를 제공합니다.

---

## 2. 방식 비교

| 방식 | 문법 신뢰도 | 유연성 | 주요 활용 |
| :--- | :---: | :---: | :--- |
| **Prompting** | 낮음 | 매우 높음 | 단순 초안, 포맷이 느슨해도 되는 작업 |
| **JSON Mode** | 보통 (유효 JSON만 보장) | 높음 | 간단한 키-값 응답 |
| **Schema / FSM 제약** | **100% (스키마 준수)** | 보통 | 프로덕션 데이터 추출, API·Tool Call 연동 |
| **Grammar (CFG)** | **100% (문법 준수)** | 낮음 | SQL, DSL, 코드 생성 |

---

## 3. 실무 설계 베스트 프랙티스

1. **스키마 단순화**: 불필요하게 깊은 중첩 구조보다 평탄하고 명확한 필드 구조를 설계합니다.
2. **필드 설명 명시**: 스키마의 각 속성에 의미와 형식을 명확히 기술(`description`)하면 내용 정확도가 크게 올라갑니다.
3. **사고 필드 분리**: 복잡한 판단이 필요한 JSON 추출에서는 `reasoning` 필드를 결론 필드보다 먼저 배치해 모델이 먼저 생각한 뒤 구조화된 값을 채우도록 유도합니다.
4. **의미 검증 분리**: Constrained Decoding은 **형식(Syntax)**을 보장할 뿐 **내용(Semantics)**의 사실성까지 보장하지 않으므로, 런타임 비즈니스 규칙 검증과 재시도(Retry) 로직을 함께 둡니다.
