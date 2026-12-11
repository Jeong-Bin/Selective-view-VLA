# Implementation Details

> 대상 실험: 2026-07-20 ~ 07-29에 수행한 최종 프로토콜 실험(`results/traj_reas/2026072*_*`).
> 모든 수치는 해당 run의 `run_info.json` / `train.log` / `traj_config.json` 및 저장된 체크포인트에서 확인한 값이다.

## 1. 데이터

**데이터셋과 분할.** nuReasoning에서 reasoning 주석이 있는 clip 2,320개를 사용하였다. clip을 seed 기반으로
90/10 분할하여 train 2,092 clip, validation 228 clip으로 나누었고, 같은 clip이 두 split에 동시에 들어가지 않도록
clip 단위로 분할하였다(`scripts/make_split.py`).

**학습 프레임.** 10Hz로 기록된 각 clip에서 10프레임 간격(1Hz)으로 프레임을 추출하였다. 이 가운데 reasoning 주석이
있는 frame 30–150 구간(clip당 약 13프레임)만 사용하였다. 주석이 없는 clip 앞뒤 프레임은 제외하였다
(`--reasoning-only`). 그 결과 train 26,928프레임, validation 2,947프레임을 얻었다.

**궤적 타깃.** `ego_state.trajectory_future`(global UTM, 50×(x, y, yaw) @10Hz)를 현재 ego pose 기준 좌표계
(x = 전방, y = 좌측)로 변환하였다. 이를 5스텝마다 서브샘플하여 **T = 10 waypoints @2Hz(5초 horizon), 각 waypoint는
(x, y, θ)**로 구성하였다. 5초 미래가 확보되지 않는 프레임은 제외하였다. waypoint는 학습셋 통계로 채널별
z-정규화하였다(mean = [18.03, −0.02, −0.002], std = [18.29, 2.43, 0.217]).

**Ego 상태.** 22차원 벡터를 사용하였다. 앞 4차원은 현재 속도·가속도 [vₓ, v_y, aₓ, a_y]이고, 나머지 18차원은 과거
3초 동안의 ego pose를 2Hz로 샘플한 6개 × (x, y, θ)를 ego 좌표계에서 flatten한 값이다. 학습셋 통계로 차원별
z-정규화하였다.

**영상 입력.** 8개 surround 카메라(front, front-left, front-right, left, right, back, back-left, back-right)의 현재
프레임만 사용하였고 과거 프레임 영상은 넣지 않았다. 원본 2816×1856 영상을 Qwen3-VL processor의 동적 해상도로
종횡비를 보존하며 416×256으로 리사이즈하였다(`max_pixels` = 125,440). 그 결과 뷰당 104개, 8뷰 합계 832개의 visual
token이 생성된다. 각 이미지 앞에는 시간·뷰 태그(예: `t = 0 (current), front-left camera`)를 텍스트로 넣었다. 그
뒤에 mission을 포함한 planning 프롬프트(`prompts/trajectory_plan_v1.txt`)를 붙였다.

**Reasoning 타깃.** 프레임별 주석으로 다음 세 종류의 텍스트를 만들고, 선택한 종류를 고정 순서
(Spatial → Decision → Counterfactual)로 이어 하나의 LM 타깃으로 사용하였다.

| 종류 | 내용 | 존재 비율 (train) |
|---|---|---|
| Spatial | 가장 가까운 객체 최대 8개의 category, 전방/좌측 오프셋, 거리 | 26,841 / 26,928 (99.7%) |
| Decision | Driving decision의 reasoning trace(자연어) | 6,435 / 26,928 (23.9%, 0.2Hz) |
| Counterfactual | 대안 행동·안전 위험 행동의 (종/횡 행동 → 위험 등급: 이유) | 6,435 / 26,928 (23.9%, 0.2Hz) |

## 2. 모델

**VLM 백본.** Qwen3-VL-2B-Instruct를 4-bit NF4(double quantization, bf16 compute)로 로드하였다. LoRA(r = 32,
α = 64, dropout = 0.1)는 language model의 `q/k/v/o_proj`, `gate/up/down_proj`에 적용하였고 vision encoder는
동결하였다. 학습되는 LoRA 파라미터는 34.9M이다. gradient checkpointing(`use_reentrant=False`)을 사용하였다.

**궤적 헤드(flow-matching DiT).** 6.91M 파라미터의 DiT를 VLM 위에 두었다.
- 입력 시퀀스: [ego state token] + [10개 waypoint token]. ego state는 2-layer MLP로 임베딩하고 learned type
  embedding을 더하였다. waypoint token에는 learned positional embedding을 더하였다.
- 블록: d_model = 256, 4 layers, 4 heads, MLP ratio 4. 각 블록은 self-attention → cross-attention → MLP 순서이다.
- AdaLN-Zero 조건은 flow time t의 sinusoidal 임베딩만 사용한다.
- 장면 정보는 cross-attention으로 들어온다. query는 waypoint token이고, key/value는 VLM 마지막 layer의 hidden
  state(이미지 + 프롬프트 토큰)를 2048→256으로 선형 투영하고 LayerNorm한 것이다.
- 모든 변조 출력과 cross-attention gate는 0으로 초기화하여 identity에서 학습을 시작하도록 하였다.
- 출력은 waypoint token별 velocity (10×3)이다.

**Rectified flow.** x₀ ~ N(0, I), x₁ = 정규화된 GT 궤적, x_t = (1−t)x₀ + t·x₁이며 타깃 velocity
v = x₁ − x₀에 대해 MSE로 학습하였다. t는 Beta(2, 2)에서 샘플하였다. 추론은 x₀ = 0에서 시작하는 결정론적 5-step
Euler 적분으로 수행하였다.

**궤적–reasoning 공동 학습.** 이미지 + 프롬프트 + reasoning 시퀀스를 VLM에 한 번 forward한다. reasoning 토큰에만
cross-entropy를 걸고, 프롬프트 구간은 label을 −100으로 마스킹한다. DiT의 cross-attention memory는 프롬프트
구간까지만 사용한다. VLM이 causal decoder이므로 이 memory는 reasoning 없이 이미지 + 프롬프트만 넣는 추론 시의
memory와 동일하다. 전체 손실은 다음과 같다.

L = L_flow + λ·L_LM (+ μ·L_gate), λ = 1.0, μ = 1.0 (selective-view 설정에서만)

## 3. Selective-view 게이트

**게이트 헤드.** 프롬프트 구간 hidden state를 mean-pool하여 2048차원 벡터를 만든다. 이 벡터를 학습셋 256개
샘플로 적합한 차원별 mean/std로 표준화한 뒤 MLP(2048 → 128 → 3, SiLU)로 진행 방향
{straight, left, right}를 분류한다. 파라미터는 0.26M이다.

**게이트 라벨.** 각 프레임의 라벨은 그 시점까지 관측된 가장 최근 Driving decision의 Lateral 값을 이월한 것이다.
과거 정보만 쓰므로 인과적이다. turn-left/right는 각각 left/right로 합쳤다. clip의 첫 decision 관측 이전 프레임은
라벨이 없으므로 게이트 손실에서 제외하였다. train 분포는 straight 16,015, left 3,818, right 3,055, 라벨 없음
4,040이다. 클래스 불균형을 고려하여 focal loss(γ = 2)를 썼고, 클래스 가중치는 역빈도를 평균 1로 정규화한 값이다.

**뷰 선택 규칙.**

| 방향 | 입력 뷰 | 뷰 수 |
|---|---|---|
| straight | front-left, front, front-right | 3 |
| left | + left, back-left, back | 6 |
| right | + right, back-right, back | 6 |
| (방향 미정: clip 첫 프레임) | 전 8뷰 | 8 |

**폐루프 동작.** clip을 시간 순으로 처리하며, 프레임 t의 입력 뷰는 프레임 t−1의 방향으로 정한다. 프레임 t에서
게이트가 예측한 방향은 프레임 t+1의 뷰 선택에 쓰인다. 방향의 출처는 학습 설정에 따라 다르다.
- **Student forcing (Select-S):** 학습과 추론 모두 게이트가 t−1에서 예측한 방향(argmax, detach)을 사용한다.
- **Teacher forcing (Select-T):** 학습 때는 t−1 프레임의 GT 라벨을 사용하고, 추론 때는 GT가 없으므로 예측 방향을
  사용한다.

뷰를 선택하는 경우, Spatial reasoning 타깃도 **실제 입력된 뷰에서 관측된 객체만으로** 다시 구성하였다. 이렇게
하면 입력에 없는 객체를 서술하도록 학습되는 것을 막을 수 있다.

## 4. 학습

**학습 경로.** 두 가지 경로를 사용하였다.

| | Frame-independent (Base) | Clip-sequential (Temp-*) |
|---|---|---|
| 처리 단위 | 프레임 단위 셔플 | clip 단위 셔플, clip 내부는 시간 순서 유지 |
| GPU당 micro-step | 1프레임 | 1 clip(약 13프레임을 순차 rollout, 프레임마다 즉시 backward) |
| Gradient accumulation | 8 | 1 |
| Optimizer update당 데이터 | 64프레임 | 8 clip ≈ 103프레임(프레임 손실 합) |
| Update 수 (10 epoch) | 4,210 (warmup 210) | 2,610 (warmup 130) |
| DDP 동기화 | 표준 DDP(`no_sync`로 누적) | clip 경계에서 gradient 수동 all-reduce |

**하이퍼파라미터.**

| 항목 | 값 |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | DiT·게이트 1e-4, LoRA 5e-5 |
| LR schedule | 전체 update의 5% linear warmup → cosine annealing to 0 |
| Gradient clipping | global norm 1.0 |
| Epochs | 10 |
| Loss weight | λ (reasoning) = 1.0, μ (gate) = 1.0 |
| Flow time 분포 / 추론 step | Beta(2, 2) / 5-step Euler |
| Precision | VLM 4-bit NF4 + bf16 compute, DiT·게이트 fp32 |
| Seeds | 12345, 1, 2 |

**모델 선택.** 매 epoch validation loss(keyframe 기준, 학습과 같은 손실)를 계산하였다. 최솟값을 기록한 epoch의
가중치를 최종 모델로 복원하여 저장과 최종 평가에 사용하였다. 선택된 epoch은 8–10 사이였다.

**하드웨어·소프트웨어.** NVIDIA RTX 4090(24GB) 8장에서 `torchrun` DDP로 학습하였다(rank당 GPU 1장, VLM + DiT
전체 복제). DataLoader는 worker 8개, prefetch factor 2로 설정하였다. clip-sequential 학습은 run당 약 8.6–10.5시간
걸렸다. 사용한 라이브러리는 PyTorch 2.6.0 (CUDA 12.4), transformers 5.12.1, PEFT 0.19.1, bitsandbytes 0.49.2이다.

## 5. 평가

**Keyframe 프로토콜.** 각 validation clip에는 Driving decision이 채워진 프레임이 3개 있다. 그중 두 번째(약 frame
100)를 keyframe으로 정하여 clip당 1개, 총 228개 샘플을 채점하였다. clip-sequential 모델은 게이트 상태를 유지하기
위해 clip 전체를 시간 순으로 rollout하되, 채점은 keyframe에서만 하였다.

**변위 오차.** 예측한 10개 waypoint 앞에 원점(t = 0)을 붙이고 선형 보간하여 51개 pose @10Hz(0–5초)로 만든다.
GT도 같은 방식으로 보간하고 (x, y)에 대해 ADE/FDE(m)를 계산하였다. 참고 기준으로는 보간된 GT의 첫 변위를
등속으로 연장한 constant-velocity 궤적을 함께 보고하였다.

**Planning score (NPS).** nuReasoning Table 3의 NPS를 다음 식으로 근사 구현하였다(`evaluation/planning_metrics.py`).

NPS = NC · DA · (0.3·EP + 0.2·CF + 0.5·HL)

- **NC:** 예측 궤적을 따라 움직이는 ego 박스와, 등속으로 전개한 주변 객체 박스 사이의 ego 과실 충돌 여부
- **DA:** 모든 waypoint가 주행 가능 영역(HD map의 lane ∪ intersection ∪ road block) 안에 있는지 여부
- **EP:** GT 경로를 따라 진행한 거리의 비율(0–1)
- **CF:** 2Hz로 리샘플한 뒤 계산한 종·횡가속도, jerk, yaw rate가 nuPlan comfort 임계값을 만족하는지 여부
- **HL:** waypoint 변위 d에 대한 mean exp(−d / 2m)

논문 대비 근사 사항은 다음과 같다. ego 박스는 4.6×2.0m로 고정하였고, 주변 객체의 미래 위치는 등속으로
전개하였으며, HL 식은 논문에 공개되지 않아 위와 같이 정의하였다.

**추론 속도.** RTX 4090 1장, batch 1 조건에서 샘플당 VLM encode와 DiT sampling 시간을 합산 측정하였다. 디스크
I/O와 캐시 영향을 없애기 위해 예열 pass를 한 번 돌린 뒤 측정 pass의 첫 샘플을 제외하고 집계하였다. planning
지표 계산 시간은 측정에서 제외하였다.

## 6. 실험 구성

| 설정 | 학습 경로 | 입력 뷰 | 게이트 (μ) | Forcing | Reasoning 타깃 | Seeds |
|---|---|---|---|---|---|---|
| Base | frame-independent | 8 | – | – | none / S / S+D / S+D+CF | 12345 |
| Temp-Base | clip-sequential | 8 | – | – | S+D+CF (D+CF 1회 추가) | 12345, 1, 2 |
| Temp-Select-S | clip-sequential | 3/6/8 (폐루프) | 1.0 | student | S+D+CF | 12345, 1 |
| Temp-Select-T | clip-sequential | 3/6/8 (폐루프) | 1.0 | teacher | S+D+CF | 12345, 1, 2 |

S = Spatial, D = Decision, CF = Counterfactual. 모든 설정에서 백본, DiT, 최적화 하이퍼파라미터, 데이터 분할,
평가 프로토콜은 동일하다. 명칭의 "Temp"는 clip 단위 시간 순서 학습·추론을 뜻하며, 과거 프레임 영상을 입력에
추가한다는 뜻이 아니다.
