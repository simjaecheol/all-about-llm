---
layout: default
title: LLM 기초 원리
has_children: true
nav_order: 10
---

# LLM 기초 원리

**LLM(Large Language Model)**이 텍스트를 이해하고 다음 토큰을 생성하기까지의 핵심 작동 원리를 단계별 흐름(Flow)으로 정리한 섹션입니다.

## 텍스트에서 생성까지의 흐름

```mermaid
flowchart LR
    A["입력 텍스트"] --> B["1. Tokenization<br/>(서브워드 분할)"]
    B --> C["2. Embedding<br/>(벡터 변환 + 위치 정보)"]
    C --> D["3. Attention<br/>(문맥 관계 가중치)"]
    D --> E["4. Transformer Block<br/>(FFN + 잔차 연결 반복)"]
    E --> F["5. Architecture<br/>(Decoder / MoE)"]
    F --> G["다음 토큰 확률 분포<br/>(+ Hallucination 원리)"]
```

## 학습 모듈

1. **[Token & Tokenization](./token.md)** — 텍스트가 BPE·SentencePiece 등으로 숫자 ID 시퀀스로 쪼개지는 과정
2. **[Embedding](./embedding.md)** — 이산적인 토큰 ID가 의미 공간의 고차원 벡터로 매핑되는 원리
3. **[Attention](./attention.md)** — Query, Key, Value 연산으로 문맥 간 중요도를 계산하는 핵심 메커니즘
4. **[Transformer](./transformer.md)** — Multi-Head Attention, FFN, LayerNorm, Residual Connection의 계층 구조
5. **[Encoder-Decoder 모델 구조](./encoder_decoder.md)** — Encoder-Only, Decoder-Only, Encoder-Decoder 및 MoE 아키텍처 비교
6. **[Hallucination](./hallucination.md)** — 확률적 다음 토큰 예측이 환각을 일으키는 구조적 원인과 완화 전략

> **연관 트랙**: Temperature·Top-p 같은 디코딩 파라미터는 [추론 & 최적화 — Decoding & Sampling](../inference/decoding-and-sampling.md)으로, Context Length 관리는 [컨텍스트 & RAG — Context Engineering](../RAG/context-engineering.md) 및 [KV Cache & Attention](../inference/kv-cache-and-attention.md)으로 통합되었습니다.
