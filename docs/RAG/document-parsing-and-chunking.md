---
layout: default
title: 문서 파싱 & 청킹 (Document Parsing)
parent: 컨텍스트 & RAG
nav_order: 2
---

# 문서 파싱 & 청킹 (Document Parsing & Chunking)

RAG 성능의 절반 이상은 검색 알고리즘이 아니라 **원본 문서를 얼마나 구조 손실 없이 파싱하고 의미 단위로 분할(Chunking)했는가**에서 결정됩니다. ("Garbage In, Garbage Out")

## 문서 Ingestion(수집·파싱·청킹) 파이프라인

```mermaid
flowchart LR
    subgraph Raw["원본 문서 유형"]
        PDF["PDF (텍스트 / 스캔)"]
        OFF["Office (Word · Excel · PPT)"]
        WEB["웹 문서 (HTML)"]
        IMG["차트 · 다이어그램 · 이미지"]
    end

    subgraph Parse["구조적 파싱 (Structural Parsing)"]
        P1["레이아웃 분석 / VLM 파싱<br/>(표 · 수식 · 헤딩 보존)"]
        P2["HTML/XML 직렬화<br/>(노이즈 태그 제거)"]
        P3["OCR / VLM 캡셔닝 /<br/>멀티모달 임베딩"]
    end

    MD["구조화된 Markdown / JSON<br/>(헤딩 계층 + 표 구조 유지)"]
    CHUNK["시맨틱 / 계층형 청킹<br/>(상위 헤더 메타데이터 상속)"]

    PDF --> P1 --> MD
    OFF --> P2 --> MD
    WEB --> P2
    IMG --> P3 --> MD
    MD --> CHUNK
```

---

## 1. 포맷별 파싱 전략

### PDF 및 복합 문서
- **텍스트 PDF vs 스캔 PDF**: 텍스트 메타데이터가 있으면 좌표 기반 추출(`PyMuPDF`, `pdfplumber`)이 가능하지만, 스캔본은 OCR이나 VLM 기반 파싱이 필수입니다.
- **구조적 파싱 (AI Layout Parsing)**: PDF는 내부적으로 논리 구조 없이 XY 좌표에 텍스트가 흩어져 있습니다. AI 기반 파서(`Docling`, `LlamaParse`, `Marker`, `Unstructured`)로 문서 레이아웃을 분석해 **헤딩(`#`), 단락, 표(`<table>`), 수식(LaTeX)이 살아 있는 Markdown/HTML**로 변환해야 RAG 품질이 크게 올라갑니다.

### Office 및 웹(HTML) 문서
- **Word (`.docx`)**: 스타일·헤딩 메타데이터를 활용해 논리적 섹션 경계를 보존합니다.
- **Excel (`.xlsx`)**: 셀을 일렬 텍스트로 이어붙이면 행·열 관계가 깨지므로, Markdown Table이나 JSON/행 단위 문장으로 직렬화합니다.
- **PowerPoint (`.pptx`)**: 슬라이드 단위로 본문·표·발표자 노트를 묶어 하나의 완결된 문맥으로 추출합니다.
- **HTML**: `<nav>`, `<aside>`, `<script>`, 광고 등 보일러플레이트 DOM 노이즈를 제거하고 핵심 본문만 Markdown으로 정제합니다.

### 문서 내 이미지·차트·다이어그램 처리
1. **전통 OCR**: 단순 텍스트 이미지에 적합하지만 그래프 추세나 다이어그램 연결 관계는 파악 불가.
2. **VLM 이미지 캡셔닝**: 차트·도표를 VLM에 입력해 핵심 수치와 인사이트를 상세 텍스트 설명으로 변환해 인덱싱 (실무에서 가장 범용적).
3. **멀티모달 임베딩**: 이미지를 텍스트로 변환하지 않고 CLIP 등 멀티모달 인코더로 직접 벡터화해 원본 이미지 자체를 검색.

---

## 2. 청킹(Chunking) 전략 비교

| 전략 | 작동 방식 | 장점 | 한계 |
| :--- | :--- | :--- | :--- |
| **고정 길이 분할** *(Fixed-size + Overlap)* | 일정 토큰 수(예: 512)마다 겹침(10~20%)을 두고 분할 | 구현이 단순하고 빠름 | 문장·표·문맥이 중간에 잘릴 위험 |
| **구조 기반 분할** *(Header/Markdown Splitter)* | `#`, `##`, `<table>` 등 문서 계층 태그 기준으로 분할 | 논리적 완결성 유지, **상위 제목 메타데이터 상속** 가능 | 사전 구조적 파싱 품질에 의존 |
| **시맨틱 청킹** *(Semantic Chunking)* | 인접 문장 간 임베딩 유사도가 급락하는 지점을 경계로 분할 | 주제 전환 지점을 정밀 포착 | 인덱싱 시 임베딩 연산 비용 증가 |
| **계층형 청킹** *(Parent-Child / Small-to-Big)* | 검색은 작은 청크(Child)로 정밀 매칭, LLM에는 넓은 부모 문맥(Parent) 전달 | **검색 정밀도와 생성 문맥 완성도를 동시에 확보** | 저장·매핑 구조 관리 필요 |

> **노이즈 제거 팁**: 파싱 단계에서 매 페이지 반복되는 머리글(Header), 바닥글(Footer), 워터마크, 페이지 번호를 먼저 제거해야 임베딩 오염과 토큰 낭비를 막을 수 있습니다.
