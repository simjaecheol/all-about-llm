---
layout: default
title: 멀티모달 (Multimodal)
nav_order: 60
---

# 멀티모달 (Multimodal) 아키텍처 원리

멀티모달 AI는 텍스트를 넘어 **이미지, 비디오, 오디오, 물리적 행동(Action)** 등 여러 모달리티를 하나의 모델 공간에서 함께 이해하고 생성하는 기술입니다.

## 통합 멀티모달 처리 흐름

```mermaid
flowchart LR
    subgraph Inputs["다양한 입력 모달리티"]
        T["텍스트"]
        I["이미지 / 비디오"]
        A["오디오 / 음성"]
    end

    subgraph Encoders["모달리티 인코더 & 토크나이저"]
        TE["Text Tokenizer"]
        VE["Vision Encoder<br/>(ViT / Patch Token)"]
        AE["Audio Encoder<br/>(Codec / Spectrogram)"]
    end

    subgraph Bridge["정렬 계층 (Alignment)"]
        P["Projection / Adapter<br/>(동일 임베딩 차원으로 투영)"]
    end

    subgraph Core["Unified Transformer"]
        LLM["LLM / Omni Backbone<br/>(Cross-Modal Self-Attention)"]
    end

    subgraph Outputs["출력 모달리티"]
        OT["텍스트 응답"]
        OA["음성 (Speech-to-Speech)"]
        OI["이미지 / 비디오 생성"]
        ACT["로봇 액션 제어 (VLA)"]
    end

    T --> TE --> LLM
    I --> VE --> P --> LLM
    A --> AE --> P --> LLM
    LLM --> OT
    LLM --> OA
    LLM --> OI
    LLM --> ACT
```

---

## 1. 아키텍처 진화: 어댑터 결합에서 네이티브 통합으로

1. **파이프라인 결합 (Early Stage)**: STT → LLM → TTS처럼 개별 모델을 직렬로 연결. 지연 시간이 크고 억양·시각 디테일 등 비언어 정보가 유실됨.
2. **인코더 + 프로젝션 결합 (VLM 표준)**: 사전학습된 Vision Encoder(ViT, CLIP 등)가 이미지를 패치 벡터로 바꾸고, 경량 Projector(MLP/Q-Former)가 이를 LLM의 텍스트 임베딩 공간에 정렬.
3. **네이티브 멀티모달 (Native Omni / Early Fusion)**: 이미지·오디오·텍스트를 모두 이산 토큰(Discrete Tokens)으로 변환해 처음부터 하나의 Transformer로 End-to-End 공동 학습. 실시간 양방향 음성 대화(sub-200ms)와 정교한 크로스모달 추론이 가능.

---

## 2. 주요 멀티모달 영역 비교

| 영역 | 입력 → 출력 | 핵심 메커니즘 | 주요 활용 |
| :--- | :--- | :--- | :--- |
| **VLM** *(Vision-Language)* | 이미지/비디오 + 텍스트 → 텍스트 | ViT 패치 인코딩 + Projection → LLM 조건부 생성 | 문서/차트 분석, UI 이해, 시각적 추론(VQA) |
| **ALM** *(Audio-Language)* | 음성 + 텍스트 → 음성/텍스트 | 오디오 토큰화 기반 End-to-End Speech-to-Speech | 실시간 감정 인식 대화, 양방향(Full-duplex) 보이스 에이전트 |
| **LMM / Omni** *(Large Multimodal)* | 텍스트·이미지·영상·오디오 → 복합 출력 | Native Early Fusion + Long Context Window | 장편 영상 분석, 실시간 화면 공유 어시스턴트 |
| **VLA / LVA** *(Vision-Language-Action)* | 시각 + 언어 지시 → 로봇 제어 액션 | 듀얼 시스템(고수준 LLM 플래너 + 저수준 Diffusion 제어) | 휴머노이드·로보틱스 End-to-End 제어 (Embodied AI) |

---

## 3. 실무 적용 시 핵심 고려사항

- **이미지 토큰 비용**: 고해상도 이미지는 수백~수천 개의 패치 토큰으로 변환되므로, 동적 해상도 타일링(Dynamic Tiling)과 컨텍스트 예산 관리가 중요합니다.
- **멀티모달 RAG 연계**: 표·차트가 많은 문서는 [문서 파싱 & 청킹](../RAG/document-parsing-and-chunking.md) 및 [Advanced & Multimodal RAG](../RAG/advanced-rag.md) 파이프라인과 결합해 처리합니다.
