---
layout: default
title: 학습 & 추론 (Training & Reasoning)
has_children: true
nav_order: 20
---

# 학습 & 추론 (Training & Reasoning)

LLM이 대규모 텍스트 코퍼스에서 기초 지식을 배우고(Pre-Training), 지시를 따르며(SFT/PEFT), 인간 가치에 정렬되고(Alignment), 스스로 깊게 사고하는 추론 모델(Reasoning)로 진화하는 전체 학습 파이프라인을 다룹니다.

## End-to-End 학습 진화 흐름

```mermaid
flowchart LR
    A["1. Pre-Training<br/>(다음 토큰 예측 · Base Model)"] --> B["2. SFT & PEFT<br/>(지시 따르기 · LoRA)"]
    B --> C["3. Alignment & RL<br/>(RLHF · DPO · KTO · GRPO)"]
    C --> D["4. Reasoning & Test-time<br/>(RLVR · CoT · 탐색 스케일링)"]
    D --> E["5. Distillation & Synthetic<br/>(소형 모델로 추론 지식 전수)"]
```

## 학습 모듈

1. **[Pre-Training](./pre-training.md)** — 대규모 비지도 학습, Masked/Causal LM, Sparse MoE·MLA 기반 파운데이션 모델 구축
2. **[SFT & PEFT (LoRA)](./sft-and-peft.md)** — Instruction Tuning 원리와 저랭크 행렬 어댑터(LoRA/QLoRA/DoRA)를 통한 효율적 미세조정
3. **[Alignment & 강화학습](./alignment.md)** — RLHF(PPO)에서 DPO, ORPO, KTO, SimPO, GRPO로의 정렬 알고리즘 진화
4. **[Reasoning & Test-time Compute](./reasoning-and-test-time-compute.md)** — System 1 vs System 2 사고, RLVR·PRM 과정 보상 학습과 추론 시간 스케일링
5. **[Distillation & Synthetic Data](./distillation-and-synthetic-data.md)** — 지식 증류(Logit/CoT Distillation), 가지치기(Pruning), 합성 데이터·RLAIF 자가 개선 루프
