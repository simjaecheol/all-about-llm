---
layout: default
title: Agent Skills (SKILL.md)
parent: 에이전트 & 프로토콜 (Agent)
nav_order: 4
---

# Agent Skills & Tool/MCP/Skills 3계층 구조

에이전트에게 수십 개의 도구(MCP)를 연결해 주더라도, **"언제 어떤 순서와 기준으로 그 도구들을 써야 전문가다운 결과가 나오는가"**라는 절차적 노하우가 없으면 일관된 품질을 내기 어렵습니다. **Agent Skills (`SKILL.md`)**는 이 절차적 전문 지식을 모듈화해 필요한 순간에만 동적으로 로드하는 아키텍처입니다.

## 점진적 공개 모델 (Progressive Disclosure) 작동 흐름

모든 스킬 지침을 시스템 프롬프트에 한꺼번에 넣으면 토큰이 폭발하고 주의력이 분산됩니다. Agent Skills는 **3단계 지연 로딩**으로 이 문제를 해결합니다.

```mermaid
sequenceDiagram
    participant U as 사용자
    participant A as 에이전트 (LLM)
    participant S as 스킬 저장소 (SKILL.md)
    participant T as 도구 (MCP / Tool Call)

    Note over A,S: 1단계: 탐색 (Discovery) — 최소 토큰 (~50 tokens/skill)
    A->>S: 등록된 스킬의 name + description 메타데이터만 로드
    U->>A: "이 PR의 보안 취약점을 리뷰해줘"

    Note over A,S: 2단계: 활성화 (Activation) — 요청 매칭 시 본문 로드
    A->>A: security-review 스킬 트리거 판단
    A->>S: SKILL.md 전체 절차 및 체크리스트 로드
    S-->>A: 상세 워크플로우 지침 주입

    Note over A,T: 3단계: 심층 참조 & 실행 (Deep Dive & Execution)
    A->>S: 필요 시 references/ 세부 규칙 문서만 추가 읽기
    A->>T: 스킬 전략에 따라 MCP 도구 순차 호출
    T-->>A: 실행 결과 (Observation)
    A->>U: 전문 기준에 맞춘 최종 리뷰 결과 반환
```

---

## Tool Call vs MCP vs Agent Skills 비교

에이전트 시스템에서 자주 혼동되는 세 계층은 경쟁 관계가 아니라 **서로 다른 층위를 담당하는 보완 구조**입니다.

| 구분 | Tool Call (기능 호출) | MCP (연결 표준) | Agent Skills (전문 지식) |
| :--- | :--- | :--- | :--- |
| **핵심 역할** | 실행 (*Action*) | 연결 (*Connectivity*) | 전략·노하우 (*Strategy*) |
| **비유** | 도구를 집는 **손 동작** | 기기를 연결하는 **USB-C 단자** | 도구를 다루는 **전문가 매뉴얼** |
| **핵심 질문** | "이 함수를 이 인자로 실행해줘" | "어떤 외부 도구/데이터가 연결되어 있지?" | "이 과업을 완수하려면 어떤 순서로 도구를 써야 하지?" |
| **구현 형태** | Structured JSON 인자 | JSON-RPC 클라이언트-서버 프로토콜 | `SKILL.md` + `references/` + `scripts/` |

---

## 시너지 예시: "보안 감사 에이전트"

1. **Agent Skills (두뇌/플레이북)**: *"의존성 파일 분석 → 취약점 패턴 점검 → 리포트 포맷 작성"* 순서를 정의한 보안 감사 스킬이 활성화됩니다.
2. **MCP (배관/연결)**: 스킬이 지시한 대로 `GitHub MCP`로 코드와 PR Diff를 가져오고, `Slack MCP`로 경고 알림을 보낼 채널에 연결합니다.
3. **Tool Call (실행 동작)**: 실제 각 단계에서 LLM이 `read_file`, `search_code`, `post_message` 같은 구체적인 **Tool Call JSON**을 생성해 실행합니다.
