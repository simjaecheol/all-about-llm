---
layout: default
title: 추론 & 최적화 (Inference & Optimization)
has_children: true
nav_order: 30
---

# 추론 & 최적화 (Inference & Optimization)

학습이 완료된 LLM이 실제 사용자 요청을 받아 **최소한의 GPU 메모리와 지연 시간(Latency)으로, 정확하고 구조화된 토큰을 생성**하기까지의 전체 추론 파이프라인과 최적화 원리를 다룹니다.

## LLM 추론 파이프라인 흐름

```mermaid
flowchart LR
    IN["입력 프롬프트"] --> PRE["Prefill 단계<br/>(병렬 연산 · KV Cache 생성)"]
    PRE --> DEC["Decode 단계<br/>(토큰 1개씩 자기회귀 생성)"]
    DEC --> LOGIT["Logits 산출"]
    LOGIT --> MASK["제약 마스킹<br/>(Structured Output / FSM)"]
    MASK --> SAMP["샘플링<br/>(Temperature · Top-p · Min-p)"]
    SAMP -->|"다음 토큰 반복<br/>(Speculative · Continuous Batching)"| DEC
    SAMP --> OUT["최종 응답 스트림"]
```

## 학습 모듈

1. **[Decoding & Sampling](./decoding-and-sampling.md)** — Greedy/Beam Search부터 Temperature, Top-k, Top-p, Min-p, Repetition Penalty가 확률 분포를 바꾸는 원리
2. **[KV Cache & Attention 최적화](./kv-cache-and-attention.md)** — Prefill vs Decode 병목, KV Cache 메모리 구조, PagedAttention, FlashAttention, Prefix Caching
3. **[추론 가속 & 서빙 엔진](./inference-acceleration.md)** — Speculative Decoding, Continuous Batching 원리 및 대표 서빙 엔진(vLLM, SGLang, TensorRT-LLM, Ollama) 비교
4. **[양자화 (Quantization)](./quantization.md)** — FP16 → INT4/3-bit 압축 원리 (AWQ, GPTQ, GGUF, EXL2, KV Cache 압축)
5. **[구조적 출력 (Structured Output)](./structured-output.md)** — FSM/CFG 기반 토큰 마스킹으로 100% 유효한 JSON·코드 스키마를 보장하는 원리
