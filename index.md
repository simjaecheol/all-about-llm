---
title: Home
layout: default
nav_order: 1
permalink: /
mermaid: true
---

# All About LLM

LLM(Large Language Model)의 핵심 작동 원리부터 학습, 추론 최적화, RAG, 에이전트, 프로덕션 운영·보안까지 **원리와 흐름(Flow) 중심**으로 정리한 지식 저장소입니다.

## 전체 학습 로드맵

```mermaid
flowchart LR
    T1["1. LLM 기초 원리"] --> T2["2. 학습 & 추론"]
    T2 --> T3["3. 추론 & 최적화"]
    T1 --> T4["4. 컨텍스트 & RAG"]
    T4 --> T5["5. 에이전트 & 프로토콜"]
    T1 --> T6["6. 멀티모달"]
    T3 --> T7["7. 평가·관측·보안"]
    T5 --> T7
```

## 역할별 추천 학습 순서

### 1. AI 애플리케이션 · 에이전트 개발자
```mermaid
flowchart LR
    A["LLM 기초 원리"] --> B["컨텍스트 & RAG"]
    B --> C["에이전트 & 프로토콜"]
    C --> D["평가·관측·보안"]
```

### 2. 서빙 · 추론 최적화 엔지니어
```mermaid
flowchart LR
    A["LLM 기초 원리"] --> B["추론 & 최적화"]
    B --> C["평가·관측·보안"]
```

### 3. 모델 연구원 · 학습 엔지니어
```mermaid
flowchart LR
    A["LLM 기초 원리"] --> B["학습 & 추론"]
    B --> C["추론 & 최적화"]
    C --> D["멀티모달"]
    D --> E["평가·관측·보안"]
```

## 목차 (7개 핵심 트랙 + 용어집)

1. **[LLM 기초 원리](./docs/LLM/)** — Token, Embedding, Attention, Transformer, Encoder-Decoder, Hallucination
2. **[학습 & 추론 (Training & Reasoning)](./docs/training/)** — Pre-Training, SFT & PEFT(LoRA), Alignment(RLHF/DPO/KTO/GRPO), Reasoning & Test-time Compute, Distillation & Synthetic Data
3. **[추론 & 최적화 (Inference & Optimization)](./docs/inference/)** — Decoding & Sampling, KV Cache & Attention 최적화, 추론 가속 & 서빙 엔진, 양자화(Quantization), 구조적 출력(Structured Output)
4. **[컨텍스트 & RAG](./docs/RAG/)** — Context & Prompt Engineering, 문서 파싱 & 청킹, 임베딩·벡터 DB·하이브리드 검색, Advanced·Agentic·Graph·Multimodal RAG
5. **[에이전트 & 프로토콜 (Agent)](./docs/agent/)** — Agent Loop & 설계 패턴, 에이전트 메모리, Tool Call & MCP, Agent Skills, 멀티 에이전트 & 오케스트레이션
6. **[멀티모달 (Multimodal)](./docs/multimodal/)** — VLM, ALM, LMM/Omni, VLA 통합 멀티모달 아키텍처
7. **[평가·관측·보안 (Ops & Safety)](./docs/ops/)** — 평가 & Agent Harness, 관측성 & Trace Flow, AI 보안 & 실행 샌드박스
8. **[용어집 (Glossary)](./docs/glossary/)** — LLM 핵심 기술 용어 사전
