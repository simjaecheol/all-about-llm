# All About LLM — Interactive Visual Guide

LLM(Large Language Model)의 핵심 작동 원리와 아키텍처 흐름(Flow)을 **Full-Canvas 애니메이션과 인터랙티브 시뮬레이터**로 직관적으로 이해할 수 있는 정적 웹 가이드입니다.

- **Live Site**: https://simjaecheol.github.io/all-about-llm/
- **구성**: **7개 핵심 트랙 · 30개 토픽** (`⚡ 인터랙티브 시뮬레이터 9개` + `▶ 스텝별 SVG Flow 애니메이션 21개`) + 전역 용어집 & 실시간 검색

## 트랙 구성

| Track | 주제 | 구성 |
| :---: | :--- | :--- |
| **01** | **LLM 기초 원리** | ⚡ Token · ⚡ Embedding · ⚡ Attention · ▶ Transformer · ▶ Enc-Dec/MoE · ▶ Hallucination |
| **02** | **학습 & 추론** | ▶ Pre-Training · ▶ SFT & LoRA · ▶ Alignment(DPO/GRPO) · ▶ Reasoning(RLVR) · ▶ Distillation |
| **03** | **추론 & 최적화** | ⚡ Sampling · ⚡ KV Cache(PagedAttn) · ▶ Acceleration · ⚡ Quantization · ⚡ Structured(FSM) |
| **04** | **컨텍스트 & RAG** | ⚡ Context Budget · ▶ Doc Parsing · ⚡ Hybrid Search · ▶ Advanced/Agentic/Graph RAG |
| **05** | **에이전트 & 프로토콜** | ▶ Agent Loop · ▶ Memory · ▶ Tool Call & MCP · ▶ Agent Skills · ▶ Multi-Agent · ▶ Persistent Agent |
| **06** | **멀티모달** | ▶ Unified Multimodal (VLM · ALM · Omni · VLA) |
| **07** | **평가·관측·보안** | ▶ Eval & Agent Harness · ▶ Observability Trace · ▶ Security & Sandbox |

## 발표·탐색 키보드 단축키

- `←` / `→` : Flow 스텝 이전 / 다음 이동
- `Space` : Flow 자동 재생 / 일시정지
- `D` : 우측 슬라이드-오버 해설 서랍 열기/닫기
- `M` : 좌측 트랙 네비게이션 열기/닫기
- `Ctrl + K` 또는 `/` : 전체 토픽 & 용어 빠른 검색
- `G` : LLM 핵심 용어집 열기

## 로컬 실행 방법 (No-Build)

별도의 `npm install`이나 빌드 없이 정적 파일 서버만 실행하면 바로 열립니다.

```bash
python -m http.server 8000
# 브라우저에서 http://localhost:8000 접속
```
