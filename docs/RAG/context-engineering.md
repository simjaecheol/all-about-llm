---
layout: default
title: Context & Prompt Engineering
parent: 컨텍스트 & RAG
nav_order: 1
---

# Context & Prompt Engineering

단순히 좋은 질문 문장을 다듬던 **Prompt Engineering**은 이제 시스템 프롬프트, RAG 검색 결과, 메모리, 도구 스키마, 대화 이력을 **제한된 Context Window 안에 적시에 정확하게 조립·압축하는 Context Engineering**으로 진화했습니다.

## Context Window 구성 및 예산 구조

```mermaid
flowchart TB
    subgraph CW["LLM Context Window (총 토큰 예산 = 입력 + Max Output Tokens)"]
        direction LR
        S["1. System Prompt<br/>역할 · 규칙 · 출력 형식"]
        T["2. Tool Schemas<br/>MCP · 함수 명세"]
        M["3. Memory / RAG<br/>장기 기억 · 검색 문서"]
        H["4. Conversation History<br/>최근 대화 · 요약 압축"]
        U["5. Current Query<br/>현재 사용자 요청"]
        O["6. Output Reserve<br/>생성용 예약 토큰"]
    end
```

---

## 1. Prompt Engineering 핵심 원칙

효과적인 지시문 설계는 여전히 Context Engineering의 기본 블록입니다.

- **명확한 역할과 제약 조건**: 모델의 페르소나, 수행 범위, 금지 사항, 출력 형식을 구조화된 구분자(XML 태그, Markdown 헤더)로 분리해 지시합니다.
- **Few-shot 예시 제공**: 추상적 설명보다 2~5개의 대표 `(입력 → 기대 출력)` 쌍을 보여주면 형식 준수와 판단 일관성이 크게 높아집니다.
- **단계적 사고 유도 (CoT)**: 복잡한 분석·추론 작업은 바로 결론을 묻기보다 중간 근거를 먼저 서술하도록 유도합니다.
- **구조화 데이터 전달**: 표나 복합 데이터는 Markdown Table, CSV, JSON처럼 행·열 관계가 보존되는 형태로 제공합니다.

---

## 2. Context Engineering의 3대 전략

긴 문맥(Long Context)을 지원하는 모델이라도 입력이 길어질수록 **주의력 분산(Lost in the Middle), KV Cache 비용 증가, 추론 지연(TTFT)** 문제가 발생합니다.

1. **동적 조립 (Context Selection / Retrieval)**
   - 모든 지식과 도구를 한꺼번에 넣지 않고, 현재 질의에 꼭 필요한 문서(RAG), 과거 기억(Memory), 스킬 지침(Progressive Disclosure)만 선별 주입합니다.
2. **압축 및 요약 (Context Compression & Compaction)**
   - 오래된 대화 턴이나 장문의 도구 실행 결과는 핵심 사실만 남기고 요약(Summarization)하거나 외부 파일/메모리로 오프로딩합니다.
3. **격리 (Context Isolation)**
   - 탐색·검색처럼 많은 노이즈 토큰을 소비하는 작업은 서브에이전트(Sub-agent)의 별도 컨텍스트에서 실행하고, 정제된 결론만 메인 컨텍스트로 돌려받습니다.

---

## 3. Context Length와 실무 주의사항

- **Context Length vs Max Tokens**: Context Length는 **입력 토큰 + 출력 토큰의 총합 상한**입니다. 입력이 커질수록 생성 가능한 출력 토큰 여유분이 줄어듭니다.
- **Lost in the Middle 현상**: 모델은 컨텍스트의 **맨 앞(System Prompt)과 맨 뒤(최근 질문)**에 가장 강하게 집중하고 중간에 파묻힌 정보는 놓치기 쉽습니다. 핵심 규칙은 앞쪽에, 가장 중요한 근거와 지시는 질문 직전에 배치하는 것이 유리합니다.
- **Prefix Caching 친화적 배치**: 자주 변하지 않는 정적 영역(System Prompt → Tool 정의 → 공통 문서)을 앞쪽에 고정하고, 매 턴 변하는 대화·질문을 뒤쪽에 배치해야 KV Cache 재사용률(Cache Hit Rate)을 극대화할 수 있습니다.
