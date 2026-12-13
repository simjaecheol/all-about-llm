---
layout: default
title: 용어집 (Glossary)
nav_order: 80
---

# 용어집 (Glossary)

LLM 아키텍처, 학습, 추론, RAG, 에이전트 생태계에서 자주 등장하는 핵심 용어를 정리했습니다.

## A
- **Agentic AI**: 단일 질의응답을 넘어 목표 달성을 위해 스스로 계획(Planning), 도구 호출(Tool Use), 반성(Reflection) 루프를 반복하는 자율 시스템.
- **Agent Harness**: 에이전트의 프롬프트, 도구 스키마, 실행 샌드박스, 루프 제어 및 평가 지표를 통합 관리하는 실행·검증 환경.
- **Attention (Self-Attention)**: 시퀀스 내 모든 토큰 간의 연관성을 Query·Key·Value 연산으로 계산해 문맥에 따라 가중치를 집중시키는 핵심 메커니즘.

## C
- **Chain-of-Thought (CoT)**: 최종 답을 내기 전 중간 추론 단계를 명시적으로 생성해 복잡한 논리·수학 문제 해결력을 높이는 기법.
- **Context Engineering**: 시스템 프롬프트, 메모리, RAG 검색 결과, 도구 스키마, 대화 이력을 제한된 Context Window 안에 동적으로 조립·압축하는 설계 방법론.

## D
- **DPO (Direct Preference Optimization)**: 별도의 보상 모델(Reward Model) 없이 선호/비선호 응답 쌍만으로 정책 모델을 직접 정렬하는 기법.

## G
- **GRPO (Group Relative Policy Optimization)**: 별도의 Critic 모델 없이 한 질문에 대해 생성된 여러 응답 그룹의 상대적 보상으로 강화학습을 수행하는 알고리즘.

## H
- **Hallucination (환각)**: 모델이 사실과 다르거나 근거 없는 정보를 그럴듯한 확률적 문장으로 생성하는 현상.
- **Human-in-the-Loop (HITL)**: 결제, DB 삭제 등 고위험 도구 실행 직전에 사람의 승인을 거치도록 강제하는 보안 설계 패턴.

## I
- **Inference-time Scaling (Test-time Compute)**: 학습 크기를 키우는 대신 추론 시점에 더 많은 사고 토큰과 탐색 연산을 투입해 추론 정확도를 높이는 패러다임.

## K
- **KV Cache**: 자기회귀(Autoregressive) 생성 시 이전 토큰의 Key·Value 행렬을 메모리에 저장해 중복 연산을 제거하는 핵심 추론 최적화 기법.

## M
- **MCP (Model Context Protocol)**: AI 호스트와 외부 도구·데이터 소스를 JSON-RPC 기반으로 표준화해 연결하는 개방형 프로토콜.
- **Mixture of Experts (MoE)**: 전체 파라미터 중 입력 토큰마다 일부 전문가(Expert) 네트워크만 선택적으로 활성화해 연산 효율을 높이는 아키텍처.

## P
- **PagedAttention**: 운영체제의 가상 메모리 페이징 기법을 KV Cache에 적용해 GPU 메모리 단편화를 제거하고 처리량을 극대화하는 기술.
- **PEFT / LoRA**: 기존 가중치를 고정하고 소수의 저랭크(Low-Rank) 행렬만 학습해 적은 VRAM으로 모델을 미세조정하는 기법.

## Q
- **Quantization (양자화)**: 모델 가중치나 KV Cache의 수치 정밀도(FP16 → INT4 등)를 낮춰 메모리 사용량을 줄이고 추론 속도를 높이는 경량화 기술.

## R
- **RAG (Retrieval-Augmented Generation)**: 외부 지식 저장소에서 관련 문서를 검색해 프롬프트 컨텍스트로 주입함으로써 최신성과 사실성을 보강하는 아키텍처.
- **RLVR (RL with Verifiable Rewards)**: 수학 정답, 코드 테스트 통과 여부 등 객관적으로 검증 가능한 신호를 보상으로 활용하는 추론 강화학습.

## S
- **Speculative Decoding**: 작은 Draft 모델이 여러 토큰을 빠르게 초안 생성하고, 큰 Target 모델이 이를 한 번에 병렬 검증해 품질 손실 없이 생성 속도를 높이는 기법.
- **Structured Output (Constrained Decoding)**: FSM이나 문법(CFG)으로 유효하지 않은 토큰의 확률을 마스킹해 100% 스키마에 맞는 JSON/코드를 보장하는 기술.

## T
- **Token / Tokenization**: LLM이 텍스트를 처리하는 최소 단위(서브워드)와 이를 정수 ID 시퀀스로 분할하는 과정.
- **Tool Call (Function Calling)**: LLM이 자연어 의도를 파악해 외부 함수를 실행할 수 있는 정형 JSON 인자를 생성하는 메커니즘.
