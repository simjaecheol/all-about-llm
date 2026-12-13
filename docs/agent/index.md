---
layout: default
title: 에이전트 & 프로토콜 (Agent)
has_children: true
nav_order: 50
---

# 에이전트 & 프로토콜 (Agent & Protocols)

LLM이 단순 질의응답을 넘어 **스스로 계획을 세우고(Planning), 기억을 유지하며(Memory), 외부 도구(Tool Call / MCP)와 전문 절차(Agent Skills)를 결합해 자율적으로 목표를 완수**하는 에이전트 아키텍처와 프로토콜 흐름을 다룹니다.

## 에이전트 실행 루프 및 생태계 흐름

```mermaid
flowchart TD
    USER["사용자 목표 입력"] --> AGENT["LLM Brain<br/>(계획 · 추론 · 반성)"]
    AGENT <--> MEM["Memory<br/>(단기 상태 · 장기 기억 · 파일)"]
    AGENT <--> SKILL["Agent Skills<br/>(점진적 공개 · 작업 노하우)"]
    AGENT -->|"Tool Call (JSON)"| MCP["MCP Client ↔ MCP Server<br/>(표준 도구 · 리소스 연결)"]
    MCP --> ENV["외부 환경 / API / 샌드박스"]
    ENV -->|"실행 결과 (Observation)"| AGENT
    AGENT -->|"목표 달성 시"| OUT["최종 결과 반환"]
```

## 학습 모듈

1. **[Agent Loop & 설계 패턴](./agent-loop-and-patterns.md)** — Agent vs Agentic AI, 4대 핵심 축(Planning·Memory·Tools·Action), ReAct·Reflection·Iterative Refinement 루프
2. **[에이전트 메모리 관리 (Memory)](./memory.md)** — 단기/장기 기억(일화·의미·절차 기억), 파일 기반 Memory Bank 및 로컬 메모리 임베딩 아키텍처
3. **[Tool Call & MCP 프로토콜](./tool-call-and-mcp.md)** — Function/Tool Calling 작동 흐름, ReAct 기반 이론, MCP의 Host-Client-Server 및 JSON-RPC 프로토콜
4. **[Agent Skills (SKILL.md)](./agent-skills.md)** — 점진적 공개 모델(Progressive Disclosure)과 Tool Call vs MCP vs Skills 3계층 비교
5. **[멀티 에이전트 & 오케스트레이션](./multi-agent.md)** — Sequential, Concurrent, Group Chat, Handoff, Magentic 패턴 및 오케스트레이션 패러다임 비교
