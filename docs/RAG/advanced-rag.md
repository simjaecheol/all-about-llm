---
layout: default
title: Advanced · Agentic · Graph · Multimodal RAG
parent: 컨텍스트 & RAG
nav_order: 4
---

# Advanced, Agentic, Graph & Multimodal RAG

단순한 `질문 → 1회 검색 → 생성` 구조(Naive RAG)는 복합 질문, 다중 문서 추론, 표·이미지 데이터에서 한계에 부딪힙니다. 이를 해결하기 위해 발전한 차세대 RAG 아키텍처 패턴을 비교합니다.

## Naive RAG에서 Agentic / Graph RAG로의 진화

```mermaid
flowchart TD
    Q["복합 사용자 질문"] --> ROUTE{"1. Query Routing & Rewriting<br/>(질문 분해 · DB 선택)"}

    ROUTE -->|"정밀 텍스트 검색"| VDB["Vector + BM25 검색"]
    ROUTE -->|"관계 · 전역 추론"| GRAPH["GraphRAG<br/>(지식 그래프 · 커뮤니티 요약)"]
    ROUTE -->|"이미지 · 차트 · 문서"| MM["Multimodal RAG<br/>(통합 임베딩 / VLM 캡션)"]

    VDB --> JUDGE{"2. Self-RAG / Agentic 검증<br/>충분한 근거가 확보되었는가?"}
    GRAPH --> JUDGE
    MM --> JUDGE

    JUDGE -->|"근거 부족 → 쿼리 재작성 후 재검색"| ROUTE
    JUDGE -->|"근거 충분 + 출처 검증"| GEN["최종 근거 기반 답변 생성"]
```

---

## 1. Modular RAG (전처리·후처리 최적화)

- **Query Rewriting & Multi-Query**: 모호한 사용자 질문을 검색에 최적화된 명확한 쿼리로 재작성하거나, 여러 관점의 하위 쿼리로 분할해 재현율을 높입니다.
- **HyDE (Hypothetical Document Embeddings)**: 질문 자체를 임베딩하는 대신, LLM이 먼저 가상의 모범 답변을 생성한 뒤 그 가상 답변의 임베딩으로 유사 문서를 검색합니다.
- **Query Routing**: 질문 유형에 따라 Vector DB, SQL DB(Text-to-SQL), 웹 검색, 사내 API 중 최적의 데이터 소스로 분기합니다.
- **Context Compression**: 검색된 청크에서 질문과 무관한 문장을 제거해 핵심 문맥만 남겨 노이즈와 토큰 비용을 줄입니다.

---

## 2. Agentic RAG & Self-RAG (능동적 검증 루프)

- **Agentic RAG**: 에이전트가 검색 도구를 스스로 제어합니다. 첫 검색 결과가 불충분하면 추가 질의를 생성하거나 다른 도구를 호출하며, 충분한 근거가 모일 때까지 **다단계(Multi-step) 조사 루프**를 수행합니다.
- **Self-RAG (Self-Reflective RAG)**:
  1. 검색이 실제로 필요한 질문인지 판단 (*Retrieve*)
  2. 가져온 문서가 질문과 관련 있는지 검증 (*IsRel*)
  3. 자신이 생성한 답변이 근거 문서에 의해 지지되는지 검증 (*IsSup*)
  - 이 자가 성찰 과정을 통해 근거 없는 환각 답변을 대폭 차단합니다.

---

## 3. GraphRAG (지식 그래프 기반 다중 홉 추론)

- **Naive RAG의 한계**: *"이 문서 묶음 전체에서 공통적으로 드러나는 핵심 리스크 테마는 무엇인가?"* 같은 **전역 요약(Global Query)**이나, 여러 문서에 흩어진 인물·사건 간 연결을 따라가는 **다중 홉(Multi-hop) 추론**에 약합니다.
- **원리**:
  1. 문서에서 **엔티티(노드)와 관계(엣지)**를 추출해 지식 그래프를 구축합니다.
  2. 밀접하게 연결된 노드들을 계층적 **커뮤니티(Community)**로 군집화하고 각 커뮤니티 요약을 사전 생성합니다.
  3. 세부 사실은 로컬 그래프 탐색으로, 거시적 질문은 커뮤니티 요약 통합으로 답변합니다.

---

## 4. Multimodal RAG

텍스트 외에 **이미지, 차트, 도면, 비디오**까지 검색 대상으로 확장하는 파이프라인입니다.

1. **통합 벡터 공간 (CLIP / 멀티모달 임베더)**: 텍스트 쿼리로 이미지 벡터를 직접 Cross-modal 검색.
2. **캡셔닝 기반 매핑**: VLM으로 차트·이미지의 상세 설명을 생성해 텍스트로 검색하되, 최종 답변 생성 시에는 **원본 이미지 파일 자체를 LMM(멀티모달 LLM)에 함께 전달**해 정보 손실을 방지합니다.
