---
layout: default
title: SFT & PEFT (LoRA)
parent: 학습 & 추론 (Training & Reasoning)
nav_order: 2
---

# SFT & PEFT (Parameter-Efficient Fine-Tuning)

사전 학습을 마친 Base Model은 문장을 이어 쓰는 능력은 뛰어나지만, 사용자의 질문에 지시대로 답하는 법은 알지 못합니다. **SFT(Supervised Fine-Tuning)**는 모델에 대화·지시 수행 형식을 학습시키고, **PEFT(LoRA 계열)**는 전체 가중치를 건드리지 않고 최소한의 자원으로 이를 달성하는 핵심 기법입니다.

## SFT & LoRA 작동 흐름

```mermaid
flowchart LR
    subgraph Full["Full Fine-Tuning"]
        X1["입력 x"] --> W1["전체 가중치 W<br/>(수십억 파라미터 전부 갱신)"] --> Y1["출력 h"]
    end

    subgraph LoRA["LoRA (PEFT)"]
        X2["입력 x"] --> W2["고정 가중치 W₀<br/>(Frozen)"]
        X2 --> A["행렬 A (d × r)"] --> B["행렬 B (r × k)"]
        W2 --> ADD(("+"))
        B --> ADD
        ADD --> Y2["출력 h = W₀x + BAx"]
    end
```

---

## 1. SFT (Instruction Following) 핵심 원리

- **목적**: `(System Prompt, Instruction, Response)` 형태의 고품질 지도 데이터로 학습하여, Base Model을 **지시를 이해하고 형식에 맞게 응답하는 Assistant**로 전환합니다.
- **Loss 마스킹**: 입력 프롬프트 토큰은 손실(Loss) 계산에서 제외하고, **모델이 생성해야 하는 응답 토큰**에 대해서만 Cross-Entropy Loss를 역전파합니다.
- **데이터 품질 > 양**: 수백만 개의 저품질 데이터보다, 다양하고 논리적으로 정제된 수천~수만 개의 고품질 Instruction 쌍이 훨씬 뛰어난 성능을 만듭니다.

---

## 2. PEFT (Parameter-Efficient Fine-Tuning) 주요 기법

거대 모델의 전체 파라미터를 업데이트하면 가중치·그래디언트·옵티마이저 상태만으로 막대한 GPU VRAM이 필요합니다. PEFT는 **원본 가중치를 동결(Freeze)**하고 소수의 학습 파라미터만 추가합니다.

### LoRA (Low-Rank Adaptation)
- **원리**: 가중치 변화량 $\Delta W$가 실제로는 낮은 내재 차원(Low Intrinsic Rank)에 존재한다는 가설에 기반하여, $\Delta W = B \cdot A$ ($r \ll \min(d, k)$)로 분해합니다.
- **추론 오버헤드 0**: 학습이 끝나면 $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$로 기존 가중치에 병합(Merge)할 수 있어 추론 지연이 전혀 없습니다.

### QLoRA (Quantized LoRA)
- **원리**: 동결된 원본 가중치 $W_0$를 **4-bit NormalFloat(NF4)**로 양자화해 VRAM에 올리고, 역전파 시 필요한 순간만 BF16으로 역양자화하며 LoRA 어댑터($A, B$)만 학습합니다.
- **효과**: 65B~70B급 대형 모델도 단일 소비자/엔터프라이즈 GPU에서 미세조정할 수 있게 메모리 장벽을 획기적으로 낮췄습니다.

### DoRA (Weight-Decomposed LoRA)
- **원리**: 가중치 행렬을 **크기(Magnitude, $m$)**와 **방향(Direction, $V$)**으로 분해하고, 방향 성분에만 LoRA 업데이트를 적용합니다.
- **효과**: Full Fine-Tuning의 학습 패턴에 훨씬 가까워져, 낮은 Rank에서도 LoRA 대비 안정적이고 높은 정확도를 보입니다.

---

## 3. 기법 비교

| 기법 | 학습 파라미터 비율 | VRAM 요구량 | 추론 지연 | 적합한 상황 |
| :--- | :---: | :---: | :---: | :--- |
| **Full SFT** | 100% | 매우 높음 | 없음 | 충분한 GPU 클러스터, 도메인 지식 대규모 주입 |
| **LoRA** | ~0.1 ~ 1% | 중간 | 없음 (병합 시) | 태스크 특화 튜닝, 멀티 어댑터 서빙 |
| **QLoRA** | ~0.1 ~ 1% | 매우 낮음 | 역양자화 소폭 | 제한된 VRAM에서 대형 모델 파인튜닝 |
| **DoRA** | ~0.1 ~ 1% | 중간 | 없음 (병합 시) | LoRA보다 정밀한 성능과 안정성이 필요할 때 |
