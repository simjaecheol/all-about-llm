---
layout: default
title: KV Cache & Attention 최적화
parent: 추론 & 최적화 (Inference & Optimization)
nav_order: 2
---

# KV Cache & Attention 최적화

LLM 서빙 성능과 긴 컨텍스트(Context Length) 처리 한계를 결정짓는 가장 큰 병목은 연산량(FLOPs) 자체가 아니라 **GPU 메모리 대역폭(HBM Bandwidth)과 KV Cache 용량**입니다.

## Prefill vs Decode & KV Cache 흐름

```mermaid
flowchart TD
    subgraph Prefill["1단계: Prefill (Compute-Bound)"]
        P["입력 프롬프트 전체 N 토큰"] --> PAR["모든 토큰을 행렬 곱으로 병렬 처리"]
        PAR --> KV["초기 K, V 행렬을 KV Cache에 저장"]
        KV --> T1["첫 번째 출력 토큰 생성 (TTFT 결정)"]
    end

    subgraph Decode["2단계: Decode (Memory-Bandwidth-Bound)"]
        TN["새 토큰 1개 입력"] --> QKV["새 토큰의 Q, K, V만 계산"]
        QKV --> APPEND["기존 KV Cache에 새 K, V 추가"]
        APPEND --> ATT["Q × 전체 KV Cache Attention 계산"]
        ATT --> NEXT["다음 토큰 1개 생성 (TPOT 결정)"]
        NEXT -->|"EOS까지 반복"| TN
    end

    T1 --> TN
```

---

## 1. 추론의 두 단계와 병목의 본질

1. **Prefill (프롬프트 처리)**: 입력 프롬프트의 모든 토큰을 한 번에 병렬 계산하여 첫 토큰을 뽑아냅니다(**TTFT**, Time To First Token 결정). GPU 연산기(Compute)를 꽉 채워 사용합니다.
2. **Decode (토큰 생성)**: 이전에 생성된 토큰을 입력으로 받아 한 번에 **1토큰씩 순차 생성**합니다(**TPOT**, Time Per Output Token 결정). 매 스텝마다 거대한 모델 가중치와 누적된 KV Cache 전체를 GPU HBM에서 불러와야 하므로 **메모리 대역폭 병목**이 발생합니다.

---

## 2. 왜 KV Cache가 핵심 장애물인가?

- KV Cache가 없으면 $N$번째 토큰을 만들 때마다 앞선 $1 \dots N-1$ 토큰의 Key·Value를 매번 다시 계산해야 합니다($O(N^2)$ 중복 연산).
- KV Cache에 저장하면 연산은 $O(N)$으로 줄지만, **시퀀스 길이(Context Length)와 동시 배치 크기(Batch Size)에 비례해 VRAM을 기하급수적으로 점유**합니다.
- 모델 아키텍처 수준에서는 **GQA(Grouped Query Attention)**와 **MLA(Multi-Head Latent Attention)**를 통해 KV 헤드 수와 차원을 압축하여 이 문제를 완화합니다.

---

## 3. 핵심 메모리·어텐션 최적화 기술

### PagedAttention (가상 메모리 페이징)
- **기존 문제**: 요청마다 최대 Context Length만큼 연속된 VRAM을 미리 예약해 두어 **내부/외부 메모리 단편화(낭비율 60% 이상)**가 발생했습니다.
- **원리**: 운영체제의 가상 메모리 페이징처럼 KV Cache를 고정 크기 **블록(Page)** 단위로 쪼개어 물리적으로 비연속적인 VRAM 공간에 동적 할당합니다.
- **효과**: 메모리 낭비를 4% 이하로 줄여 동일 GPU에서 동시 처리량(Throughput)을 수배 향상시킵니다.

### FlashAttention (IO-Aware 커널 융합)
- **원리**: 느린 GPU 주 메모리(HBM)와 매우 빠른 온칩 메모리(SRAM)의 속도 차이에 주목합니다. 거대한 $N \times N$ Attention 행렬을 HBM에 쓰지 않고, 타일(Tile) 단위로 쪼개 **SRAM 안에서 Softmax와 행렬 곱을 한 번에 계산(Tiling & Recomputation)**합니다.
- **효과**: 메모리 복잡도를 $O(N^2)$에서 $O(N)$으로 낮추고, 정확한 Attention 결과를 유지하면서 속도를 2~4배 이상 가속합니다.

### Prefix Caching (RadixAttention)
- **원리**: 여러 요청이 공유하는 공통 시스템 프롬프트, RAG 공통 문서, 멀티턴 대화의 이전 턴에 대한 **KV Cache 블록을 해시/트리(Radix Tree)로 캐싱해 재사용**합니다.
- **효과**: 반복 Prefill 연산을 생략해 TTFT를 극적으로 단축하고 GPU 연산 비용을 절감합니다.

### Sparse Attention & KV Cache 압축
- **Sliding Window / Attention Sink**: 최근 인접 토큰과 초기 앵커 토큰(Sink)만 집중적으로 유지해 초장문 문맥에서도 메모리 증가를 제한합니다.
- **KV Cache Quantization**: 가중치뿐 아니라 캐시된 K, V 텐서 자체를 FP8/INT4/3-bit(TurboQuant 등)로 양자화해 컨텍스트 수용량을 수배 늘립니다.
