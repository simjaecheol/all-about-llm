---
layout: default
title: Tool Call & MCP 프로토콜
parent: 에이전트 & 프로토콜 (Agent)
nav_order: 3
---

# Tool Call & MCP (Model Context Protocol)

LLM은 본질적으로 텍스트(토큰)만 입출력하는 순수 연산기입니다. **Tool Call**은 모델이 외부 함수를 호출할 의도를 정형 JSON으로 표현하는 메커니즘이며, **MCP(Model Context Protocol)**는 수많은 AI 애플리케이션과 외부 도구·데이터 소스를 N×M 통합 지옥 없이 하나로 연결하는 개방형 통신 표준입니다.

## Tool Call ↔ MCP 통합 통신 시퀀스

```mermaid
sequenceDiagram
    participant U as 사용자
    participant H as MCP Host (AI 앱 / 에이전트)
    participant L as LLM
    participant C as MCP Client
    participant S as MCP Server (GitHub / DB / Slack)

    Note over C,S: 1. 초기화 & 기능 협상 (JSON-RPC 2.0)
    C->>S: initialize / tools/list
    S-->>C: 사용 가능한 Tools · Resources · Prompts 스키마

    U->>H: "최근 실패한 빌드 로그를 분석해줘"
    H->>L: 질문 + 도구 JSON 스키마 전달
    Note over L: 2. Tool Call 결정 (Structured Output)
    L-->>H: tool_call: get_build_logs(status="failed")

    H->>C: 도구 실행 위임
    C->>S: tools/call (JSON-RPC)
    S-->>C: 실행 결과 반환 (Observation)
    C-->>H: 결과 전달

    H->>L: 기존 대화 + Tool Result 재전달
    L-->>U: 로그 원인 분석 및 최종 답변
```

---

## 1. Tool Call (Function Calling) 작동 원리

1. **스키마 주입**: 애플리케이션이 호출 가능한 함수 목록(이름, 설명, JSON Schema 매개변수)을 LLM 컨텍스트에 전달합니다.
2. **의도 추론 & 인자 생성**: LLM은 직접 함수를 실행하지 않습니다. 대신 `"이 함수를 이 JSON 인자로 실행해 달라"`는 구조화된 Tool Call 객체를 생성합니다. (병렬 다중 도구 호출 지원)
3. **런타임 실행 & 결과 주입**: 애플리케이션(또는 MCP Server)이 실제로 함수를 실행하고, 반환된 결과(Observation)를 `tool` 역할 메시지로 모델에 다시 전달합니다.
4. **이론적 기반**: **ReAct(2022)**의 `Thought → Action → Observation` 교차 추론 패러다임과 **Toolformer(2023)**의 자가 지도 도구 호출 학습이 현대 에이전틱 런타임의 토대가 되었습니다.

---

## 2. MCP (Model Context Protocol) 아키텍처

기존에는 AI 앱(M개)마다 외부 서비스(N개) 커넥터를 따로 구현해야 하는 **M×N 통합 문제**가 있었습니다. MCP는 "AI 생태계의 USB-C"처럼 표준 프로토콜을 정의해 이를 **M+N**으로 단순화합니다.

### 핵심 구성 요소
- **MCP Host**: 사용자가 사용하는 AI 애플리케이션 (IDE, 챗봇, 에이전트 런타임).
- **MCP Client**: Host 내부에서 각 MCP Server와 1:1 세션을 유지하고 기능을 협상(Capability Negotiation)하는 프로토콜 클라이언트.
- **MCP Server**: 실제 로컬 파일, DB, GitHub, Slack 등과 연동해 표준 인터페이스로 노출하는 경량 서버.

### 3대 핵심 프리미티브 (Capabilities)

| 프리미티브 | 역할 | 방향 / 방식 | 예시 |
| :--- | :--- | :--- | :--- |
| **Tools** | 행동 수행 (*Doing*) | 모델 주도 호출 → 결과 반환 | `run_sql`, `create_issue`, `send_slack` |
| **Resources** | 데이터 제공 (*Knowing*) | URI 기반 읽기 전용 컨텍스트 (+ 구독) | `mcp://repo/README.md`, 로그 스트림 |
| **Prompts** | 작업 템플릿 (*Thinking*) | 사용자/앱 주도 표준 워크플로우 주입 | `code-review`, `incident-analysis` |

### 전송 레이어 (Transport Layers)
- **Stdio (로컬)**: Host가 Server를 자식 프로세스로 띄워 `stdin/stdout`으로 직접 JSON-RPC 2.0 통신. 별도 네트워크 노출이 없어 로컬 개발 도구에 가장 안전하고 빠릅니다.
- **Streamable HTTP / SSE (원격)**: HTTP POST 요청과 서버 스트리밍(SSE)을 결합해 원격 클라우드 환경의 공유 MCP 서버와 인증(OAuth/Bearer) 기반으로 통신합니다.
