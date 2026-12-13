---
layout: default
title: 양자화 (Quantization)
parent: 추론 & 최적화 (Inference & Optimization)
nav_order: 4
---

# 양자화 (Quantization)

양자화는 LLM의 가중치(Weights)와 활성화(Activations)·KV Cache의 수치 정밀도(Precision)를 낮추어 **모델 메모리(VRAM)를 1/4 이하로 줄이고 메모리 대역폭 병목을 완화해 추론 속도를 높이는** 핵심 경량화 기술입니다.

## 비트 정밀도 압축 흐름

```mermaid
flowchart LR
    FP32["FP32 (32-bit)<br/>70B 모델 ≈ 280 GB"] --> FP16["FP16 / BF16 (16-bit)<br/>70B 모델 ≈ 140 GB"]
    FP16 --> FP8["FP8 / INT8 (8-bit)<br/>70B 모델 ≈ 70 GB"]
    FP8 --> INT4["INT4 (AWQ / GPTQ / GGUF)<br/>70B 모델 ≈ 35~40 GB"]
```

---

## 1. 양자화의 기본 원리

- **선형 매핑 (Affine Quantization)**: 연속적인 부동소수점 범위 $[r_{\min}, r_{\max}]$를 정수 범위(예: 4-bit 기준 $-8 \dots 7$)로 스케일(Scale)과 영점(Zero-point)을 이용해 매핑합니다.
- **PTQ vs QAT**:
  - **PTQ (Post-Training Quantization)**: 학습이 끝난 모델에 소량의 Calibration 데이터만 통과시켜 빠르게 양자화 (대부분의 LLM에서 표준).
  - **QAT (Quantization-Aware Training)**: 학습/파인튜닝 단계에서 양자화 오차를 시뮬레이션해 극저비트(1~2bit)에서도 정확도를 방어.
- **그룹 양자화 (Group-wise Quantization)**: 텐서 전체에 하나의 스케일을 쓰면 이상치(Outlier) 때문에 정밀도가 무너지므로, 64~128개 가중치 블록마다 별도 스케일을 부여해 품질 손실을 최소화합니다.

---

## 2. 주요 양자화 기법 비교

| 기법 | 주요 타겟 | 핵심 원리 | 강점 |
| :--- | :--- | :--- | :--- |
| **AWQ** | NVIDIA GPU (vLLM 등) | 활성화 값이 큰 **중요 가중치(Salient Weights, ~1%)**를 선별 보호 | 높은 정확도 보존력, 멀티모달 모델에도 강함 |
| **GPTQ** | NVIDIA GPU (TensorRT 등) | 레이어별 역헤시안(Inverse-Hessian) 기반 오차 최소화 | 성숙한 생태계, 4-bit 안정적 추론 속도 |
| **GGUF** | CPU / Apple Silicon / GPU | `llama.cpp` 단일 바이너리 포맷, 레이어별 **GPU+RAM 하이브리드 오프로딩** | 하드웨어 범용성 최강, 로컬 PC/Mac 필수 |
| **EXL2** | NVIDIA GPU (로컬) | 중요도에 따라 레이어별 **가변 비트율(bpw)** 혼합 할당 | VRAM 용량에 맞춘 세밀한 튜닝과 초고속 생성 |
| **KV Cache 양자화** *(FP8 / TurboQuant)* | 긴 문맥(Long-Context) 서빙 | 가중치가 아닌 **KV Cache 텐서**를 회전 변환·저비트 압축 | 3~4bit 수준으로 6배 이상 KV 메모리 절감 |

---

## 3. 실무 선택 가이드

1. **프로덕션 GPU 서빙 (vLLM / SGLang / TensorRT-LLM)**: H100 이상이면 **FP8**, VRAM 절감이 중요하면 **AWQ / GPTQ (4-bit)**를 우선 검토합니다.
2. **로컬 PC / Mac / 온디바이스**: **GGUF (Q4_K_M / Q6_K)** 포맷으로 CPU+GPU 오프로딩을 활용합니다.
3. **초장문 컨텍스트·대규모 동시 접속**: 가중치 양자화와 함께 **FP8/저비트 KV Cache 양자화**를 병행하면 처리량이 크게 개선됩니다.
