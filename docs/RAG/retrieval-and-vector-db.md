---
layout: default
title: 임베딩·벡터 DB·하이브리드 검색
parent: 컨텍스트 & RAG
nav_order: 3
---

# 임베딩·벡터 DB·하이브리드 검색 (Retrieval Pipeline)

청킹된 문서를 의미 벡터로 변환해 저장하고, 사용자 질문에 가장 관련성이 높은 근거 문서를 정밀하게 찾아내는 **RAG의 핵심 검색(Retrieval) 엔진 원리**를 다룹니다.

## 하이브리드 검색 & 리랭킹 흐름

```mermaid
flowchart LR
    Q["사용자 질문"] --> DENSE["Dense 검색<br/>(Vector DB · 코사인 유사도)"]
    Q --> SPARSE["Sparse 검색<br/>(BM25 · 키워드 정확 일치)"]

    DENSE -->|"Top-K 의미 후보"| FUSE["결과 결합<br/>(RRF: Reciprocal Rank Fusion)"]
    SPARSE -->|"Top-K 키워드 후보"| FUSE

    FUSE -->|"상위 20~50개 후보"| RERANK["Cross-Encoder Re-ranker<br/>(질문-문서 쌍 정밀 재채점)"]
    RERANK -->|"최종 Top-3~5 핵심 근거"| LLM["LLM 컨텍스트 주입"]
```

---

## 1. RAG에서의 임베딩과 유사도 계산

- 텍스트 청크를 고차원 숫자 벡터로 매핑합니다. (토큰-임베딩의 수학적 원리는 [LLM 기초 — Embedding](../LLM/embedding.md) 참조)
- **대표 유사도 지표**:
  - **코사인 유사도 (Cosine Similarity)**: 두 벡터 사이 각도의 코사인 값으로, 문서 길이와 무관하게 **의미 방향의 유사성**을 측정 (가장 범용적).
  - **내적 (Dot Product)**: 정규화된 벡터에서는 코사인 유사도와 동일하며 연산이 가장 빠름.
  - **유클리드 거리 (L2)**: 벡터 공간에서 두 점 사이의 직선 거리.
- **임베딩 모델 선택 기준**: 다국어(한국어) 지원 여부, 입력 토큰 길이, 벡터 차원(Matryoshka 차원 축소 지원 여부), 도메인 특화 파인튜닝 필요성.

---

## 2. 벡터 데이터베이스와 ANN 인덱싱

수백만~수억 개의 고차원 벡터를 전수 비교(KNN, $O(N)$)하면 실시간 응답이 불가능하므로, 약간의 정확도를 양보해 속도를 수백 배 높이는 **ANN(Approximate Nearest Neighbor)** 인덱스를 사용합니다.

| 인덱스 구조 | 작동 원리 | 특징 |
| :--- | :--- | :--- |
| **HNSW** *(Hierarchical Navigable Small World)* | 다층 계층 그래프를 타고 상위 레이어에서 빠르게 근접한 뒤 하위 레이어에서 정밀 탐색 | 검색 속도와 재현율(Recall) 최상, 메모리 사용량이 상대적으로 높음 |
| **IVF** *(Inverted File Index)* | 벡터 공간을 K개 클러스터(Centroid)로 분할해 질문과 가까운 일부 클러스터만 탐색 | 대규모 데이터에서 메모리 효율적 (PQ 양자화와 결합해 압축 가능) |

- **메타데이터 필터링 (Pre-filtering / Post-filtering)**: 날짜, 부서, 접근 권한(ACL), 문서 출처 등 구조화 조건을 벡터 검색과 결합해 정확도와 보안을 동시에 확보합니다.

---

## 3. 왜 하이브리드 검색 + 리랭킹이 표준인가?

1. **Dense(벡터) 검색의 한계**: 의미적 유사성("자동차" ↔ "차량")은 잘 찾지만, **정확한 고유명사, 에러 코드(`ERR-5042`), 제품 모델명** 매칭에는 취약합니다.
2. **Sparse(BM25) 검색의 상호보완**: 단어 빈도·역문서 빈도 기반으로 정확한 키워드와 고유 식별자를 놓치지 않습니다.
3. **RRF (Reciprocal Rank Fusion)**: 서로 스케일이 다른 Dense 점수와 BM25 점수를 순위(Rank) 기반 공식 $\sum \frac{1}{k + \text{rank}_i}$로 안정적으로 통합합니다.
4. **Bi-Encoder vs Cross-Encoder Re-ranking**:
   - 1차 검색(Bi-Encoder)은 질문과 문서를 따로 임베딩해 매우 빠르지만 세부 상호작용을 놓칩니다.
   - 2차 리랭킹(Cross-Encoder)은 1차 후보 20~50개만 `(질문, 문서)` 쌍으로 함께 Attention 연산해 정밀 순위를 다시 매깁니다. **속도(1차)와 정확도(2차)를 모두 잡는 핵심 단계**입니다.
