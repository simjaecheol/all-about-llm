---
layout: default
title: 관측성 & Trace Flow (Observability)
parent: 평가·관측·보안 (Ops & Safety)
nav_order: 2
---

# 관측성 & Trace Flow (LLM Observability)

전통적인 웹 서비스는 HTTP 상태 코드와 에러 스택만으로 원인을 찾을 수 있지만, LLM·에이전트 시스템은 **HTTP 200 OK를 반환하면서도 환각·잘못된 검색·무한 도구 루프**에 빠질 수 있습니다. 따라서 애플리케이션 내부의 **사고 궤적(Trace/Span)**과 서빙 인프라의 **지연·메모리 지표**를 함께 관측해야 합니다.

## 계층형 Trace & Span 관측 구조

```mermaid
flowchart TD
    TRACE["Trace: 사용자 요청 전체 (Total 2.4s · 3,200 tokens · $0.008)"]
    TRACE --> S1["Span 1: Query Rewrite (LLM · 280ms)"]
    TRACE --> S2["Span 2: Hybrid Retrieval (Vector + BM25 · 120ms)"]
    TRACE --> S3["Span 3: Re-ranking (Cross-Encoder · 190ms)"]
    TRACE --> S4["Span 4: Tool Call — get_order_status (MCP · 340ms)"]
    TRACE --> S5["Span 5: Final Generation (LLM · TTFT 310ms · Total 1.47s)"]
    S5 -.->|"샘플링 비동기 전송"| EVAL["온라인 평가 (Groundedness / Hallucination Score)"]
```

---

## 1. 애플리케이션 계층 관측 (Tracing — Langfuse / Phoenix / LangSmith 계열)

- **Trace (요청 단위)**: 사용자의 단일 요청 시작부터 최종 응답까지의 전체 생명주기.
- **Span (단계 단위)**: 프롬프트 조립, RAG 검색 결과(문서 ID·유사도 점수), 개별 LLM 호출(입출력 토큰·비용), 도구 호출 인자 및 반환값, 서브에이전트 분기 등 세부 실행 노드.
- **Prompt Versioning & Dataset 연결**: 특정 버전의 프롬프트 변경이 실제 프로덕션 지연·비용·품질 점수에 어떤 영향을 미쳤는지 비교하고, 실패한 Trace를 원클릭으로 평가 데이터셋(Golden Dataset)으로 승격해 회귀 테스트에 재투입합니다.

---

## 2. 서빙·인프라 계층 핵심 지표 (Prometheus / Grafana 계열)

자체 모델 서빙(vLLM, SGLang, TensorRT-LLM 등)을 운영할 때 병목을 진단하는 핵심 메트릭입니다.

### ① 사용자 체감 지연 (Latency)
- **TTFT (Time To First Token)**: 요청 전송 후 첫 토큰이 화면에 찍히기까지의 시간. 주로 **Prefill 연산량, 프롬프트 길이, 대기열(Queue)**에 좌우됨.
- **TPOT (Time Per Output Token)**: 첫 토큰 이후 토큰 1개당 생성 간격. 스트리밍의 부드러움을 결정하며 **GPU 메모리 대역폭과 배치 크기**에 좌우됨.
- **E2E Latency**: 전체 응답 완료 시간 (`TTFT + TPOT × 출력 토큰 수`, p50/p95/p99로 추적).

### ② 처리량과 GPU 리소스 (Throughput & Memory)
- **KV Cache Usage (%)**: 서빙 안정성의 가장 중요한 지표. 포화 상태(90%+)에 도달하면 요청이 대기열에 쌓이거나 Preemption(중단·재계산)이 발생해 TTFT가 급등합니다.
- **Prefix Cache Hit Rate**: 시스템 프롬프트·공통 문맥의 KV Cache 재사용률. 높을수록 TTFT와 연산 비용이 크게 절감됩니다.
- **Queue Length & Tokens/sec**: 대기 요청 수가 지속 증가하면 오토스케일링(Scale-out) 시점입니다.
