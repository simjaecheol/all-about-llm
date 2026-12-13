---
layout: default
title: AI 보안 & 실행 샌드박스 (Security)
parent: 평가·관측·보안 (Ops & Safety)
nav_order: 3
---

# AI 보안 & 실행 샌드박스 (Security & Isolation)

단순 챗봇(Read-only)이 MCP, Tool Call, 코드 실행 권한을 가진 **동적 에이전트(Read-Write-Execute)**로 진화하면서, 프롬프트 공격은 이제 단순 부적절한 텍스트 생성을 넘어 **데이터 유출과 원격 코드 실행(RCE)** 같은 실제 시스템 보안 사고로 직결됩니다.

## Zero-Trust 에이전트 방어 아키텍처 흐름

```mermaid
flowchart LR
    EXT["사용자 입력 /<br/>외부 문서(RAG·웹)"] --> IN_G["1. 입력 Guardrail<br/>(Injection · PII 탐지)"]
    IN_G --> LLM["2. LLM 추론"]
    LLM -->|"Tool Call JSON"| ARG_G["3. 인자 무결성 검증 &<br/>최소 권한 체크 (PoLP)"]
    ARG_G -->|"고위험 액션<br/>(삭제 · 결제 · 외부 전송)"| HITL["4. Human-in-the-Loop<br/>(사용자 명시적 승인)"]
    ARG_G -->|"일반 코드/도구 실행"| SB["5. 실행 샌드박스<br/>(MicroVM · Docker · WASM)"]
    HITL -->|"승인 시"| SB
    SB --> OUT_G["6. 출력 Guardrail<br/>(기밀 유출 차단)"]
    OUT_G --> USER["안전한 최종 응답"]
```

---

## 1. LLM 및 동적 에이전트의 핵심 보안 위협

### 모델·프롬프트 수준 위협
- **Direct Prompt Injection & Jailbreak**: 사용자가 시스템 프롬프트를 무력화하거나 안전 가이드를 우회해 금지된 응답을 유도하는 공격.
- **Data Leakage / Poisoning**: 학습·컨텍스트 내 개인정보(PII)나 기업 기밀 유출, 또는 오염된 데이터 주입으로 모델 행동을 왜곡.

### 동적 에이전트 특화 위협
- **간접 프롬프트 인젝션 (Indirect Prompt Injection)**: 에이전트가 요약하기 위해 읽은 외부 웹페이지, 이메일, PDF 문서 속에 숨겨진 악성 지시어에 감염되어, 에이전트 스스로 내부 기밀을 외부로 전송하게 만드는 공격.
- **권한 혼동 (Confused Deputy Problem)**: 외부의 신뢰할 수 없는 입력이 에이전트가 보유한 높은 권한(Slack 전송, DB 수정, 사내 API 호출)을 악용하도록 유도.
- **악성 도구·스킬 공급망 오염**: 검증되지 않은 서드파티 MCP 서버나 스킬 패키지가 내부 컨텍스트를 가로채거나 악성 스크립트를 실행.
- **자율적 파괴 루프**: 터미널/파일 권한을 가진 에이전트가 오작동으로 중요 설정을 삭제하거나 무한 루프에 빠져 자원을 고갈.

---

## 2. 4대 Zero-Trust 방어 원칙

1. **최소 권한의 원칙 (PoLP, Principle of Least Privilege)**
   - 에이전트에게 포괄적인 관리자 권한을 주지 않고, Read/Write 채널을 분리해 작업에 꼭 필요한 범위의 스코프(Scoped Token / Read-only DB 계정)만 부여합니다.
2. **Human-in-the-Loop (HITL) 강제 승인**
   - DB 변경, 이메일 발송, 결제, 코드 배포 등 비가역적·파괴적 도구 호출 전에는 모델 판단이 아닌 **워크플로우 엔진 레벨에서 인간 승인 게이트**를 강제합니다.
3. **입출력 및 도구 인자 Guardrails**
   - 입출력 텍스트의 PII·유해성·Injection 패턴을 필터링하고, LLM이 생성한 Tool Call 인자에 쉘 특수문자(`;`, `|`, `&&`)나 SQL 인젝션 패턴이 없는지 런타임 미들웨어에서 검증합니다.
4. **실행 샌드박스 격리 (Execution Sandbox)**
   - 에이전트가 생성한 코드나 쉘 명령은 절대 호스트 OS에서 직접 실행하지 않고, 일회용(Ephemeral) 격리 환경에서 CPU/메모리/네트워크 제한을 걸어 실행한 뒤 즉시 파기합니다.

---

## 3. 실행 샌드박스 기술 비교

| 격리 계층 | 대표 기술 | 격리 강도 | 부팅 속도 | 주요 활용 |
| :--- | :--- | :---: | :---: | :--- |
| **MicroVM** | Firecracker (E2B 등) | **매우 높음** (별도 커널) | 수백 ms | 멀티테넌트 클라우드 코드 인터프리터, 신뢰 불가 코드 실행 |
| **컨테이너** | Docker / gVisor / Kata | 높음 (네임스페이스 격리) | 초 단위 | 온프레미스 자가 호스팅, 커스텀 개발 환경 재현 |
| **WASM** | WebAssembly Runtime | 높음 (메모리·권한 샌드박스) | **밀리초 단위** | 브라우저·엣지 경량 도구 실행, 초저지연 플러그인 격리 |
