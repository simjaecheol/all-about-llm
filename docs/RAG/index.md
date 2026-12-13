---
layout: default
title: 컨텍스트 & RAG
has_children: true
nav_order: 40
---

# 컨텍스트 & RAG (Context Engineering & RAG)

LLM의 지식 한계와 환각(Hallucination)을 극복하기 위해 **제한된 Context Window 안에 최적의 정보를 동적으로 조립(Context Engineering)**하고, 외부 문서를 **파싱 → 청킹 → 검색 → 증강 생성(RAG)**하는 전체 데이터 파이프라인을 다룹니다.

## End-to-End Context & RAG 파이프라인 흐름

```mermaid
flowchart LR
    subgraph Ingest["오프라인 인덱싱 (Ingestion)"]
        DOC["원본 문서<br/>(PDF · Office · HTML · 이미지)"] --> PARSE["문서 파싱<br/>(OCR · VLM · 구조화 MD)"]
        PARSE --> CHUNK["시맨틱 청킹<br/>(헤더 · 메타데이터 보존)"]
        CHUNK --> EMB["임베딩 & 인덱싱<br/>(Vector DB + BM25)"]
    end

    subgraph Online["온라인 검색 & 컨텍스트 조립"]
        Q["사용자 질문"] --> REWRITE["쿼리 라우팅 / 재작성"]
        REWRITE --> RET["하이브리드 검색 & 리랭킹<br/>(Dense + Sparse + Cross-Encoder)"]
        EMB -.-> RET
        RET --> CTX["Context Window 조립<br/>(System + Memory + Retrieved + Tools)"]
        CTX --> LLM["LLM 생성 / 자가 검증<br/>(Agentic · Self-RAG)"]
    end
```

## 학습 모듈

1. **[Context & Prompt Engineering](./context-engineering.md)** — 단일 프롬프트 작성 원칙에서 Context Window 예산 설계·동적 컨텍스트 조립으로의 진화
2. **[문서 파싱 & 청킹 (Document Parsing)](./document-parsing-and-chunking.md)** — PDF, Office, HTML, 이미지/차트 문서를 구조적 Markdown으로 변환하고 시맨틱 청킹하는 원리
3. **[임베딩·벡터 DB·하이브리드 검색](./retrieval-and-vector-db.md)** — 벡터 유사도, ANN 인덱스(HNSW/IVF), BM25 + Dense 하이브리드 검색과 Re-ranking 흐름
4. **[Advanced · Agentic · Graph · Multimodal RAG](./advanced-rag.md)** — Modular RAG, Self-RAG, 지식 그래프 기반 GraphRAG, 멀티모달 RAG 아키텍처
