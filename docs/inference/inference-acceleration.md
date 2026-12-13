---
layout: default
title: 추론 가속 & 서빙 엔진
parent: 추론 & 최적화 (Inference & Optimization)
nav_order: 3
---

# 추론 가속 & 서빙 엔진 (Acceleration & Serving)

KV Cache 최적화로 메모리를 확보했다면, 다음 단계는 **토큰 생성 속도(Latency)를 줄이고 동시 요청 처리량(Throughput)을 극대화**하는 추론 가속 알고리즘과 서빙 엔진 아키텍처입니다.

## Speculative Decoding 작동 흐름

```mermaid
flowchart LR
    CTX["현재 컨텍스트"] --> DRAFT["소형 Draft 모델<br/>(빠르게 K=4 토큰 초안 생성)"]
    DRAFT -->|"후보 [t₁, t₂, t₃, t₄]"| TARGET["대형 Target 모델<br/>(단 1회 Forward로 병렬 검증)"]
    TARGET --> CHECK{"확률 분포 검증"}
    CHECK -->|"t₁, t₂ 통과 / t₃ 불일치"| ACCEPT["t₁, t₂ 확정 + t₃' 교정 생성"]
    ACCEPT -->|"1스텝에 3토큰 획득 (품질 100% 동일)"| CTX
```

---

## 1. 핵심 추론 가속 기법

### Speculative Decoding (투기적 디코딩)
- **문제**: Decode 단계는 메모리 대역폭 병목 때문에 토큰 1개를 처리하나 5개를 한 번에 검증하나 GPU 소요 시간이 거의 같습니다.
- **원리**: 작고 빠른 **Draft 모델**(또는 Medusa/EAGLE 같은 경량 예측 헤드)이 다음 $K$개 토큰을 빠르게 예측하고, 큰 **Target 모델**이 이 $K$개 토큰을 **단 한 번의 병렬 Forward Pass로 검증**합니다.
- **보장**: 수학적 수용/거부 샘플링(Rejection Sampling)을 사용해 **최종 출력 분포는 Target 모델 단독 실행과 100% 동일**하면서 속도는 1.5~3배 빨라집니다.

### Continuous Batching (Iteration-Level Scheduling)
- **기존 Static Batching의 한계**: 배치 내 모든 요청이 끝날 때까지 GPU가 가장 긴 응답을 기다려야 하므로, 먼저 끝난 슬롯이 유휴 상태로 낭비됩니다.
- **원리**: 요청 단위가 아니라 **토큰 1개 생성 스텝(Iteration) 단위**로 스케줄링합니다. 한 요청이 EOS 토큰을 만나 종료되는 즉시 그 슬롯에 새 요청을 끼워 넣어 GPU 활용률을 극대화합니다.

### Chunked Prefill & Prefill-Decode 분리 (Disaggregation)
- **Chunked Prefill**: 긴 입력 프롬프트의 Prefill이 진행 중 Decode 요청을 막지 않도록, Prefill을 작은 청크로 쪼개 Decode 배치와 섞어 실행합니다.
- **PD Disaggregation**: 연산 집약적(Compute-bound)인 Prefill 전용 GPU 노드와 메모리 집약적(Memory-bound)인 Decode 전용 GPU 노드를 분리 배치해 TTFT와 TPOT 간 간섭을 원천 차단합니다.

---

## 2. 대표 LLM 서빙 엔진 비교

실무에서 위 가속 기술들이 집약된 대표적인 오픈소스 서빙 엔진 생태계입니다.

| 엔진 | 핵심 기술 / 아키텍처 | 강점 및 추천 환경 |
| :--- | :--- | :--- |
| **vLLM** | PagedAttention, Continuous Batching, Chunked Prefill | 사실상 프로덕션 표준. 폭넓은 모델/양자화 지원과 높은 처리량 |
| **SGLang** | RadixAttention(자동 Prefix 캐싱), 고속 FSM 구조화 출력 | 멀티턴 대화, 에이전트 루프, JSON 제약 생성이 많은 워크로드에 최강 |
| **TensorRT-LLM** | NVIDIA GPU 특화 C++/CUDA 커널 컴파일, FP8/INT4 최적화 | NVIDIA H100/B200 등 대규모 GPU 인프라에서 극한의 성능·지연 최소화 |
| **Ollama / llama.cpp** | GGUF 포맷, CPU+GPU 하이브리드 오프로딩, Apple Metal 지원 | 로컬 개발 환경, 엣지 디바이스, 간편한 단일 바이너리 실행 |
