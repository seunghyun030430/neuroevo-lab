# Pyramidal Neuroevolution Lab

대뇌 피질 **2구획 피라미드 뉴런**(basal/apical 분리 + BAC 곱셈 게이팅 + 동시발화 헤브 가소성)으로 만든 신경망이,
매 에피소드 조건이 바뀌는 가상 생태계에서 점 뉴런 MLP/GRU보다 더 나은 **메타 적응·일반화**를 보이는지
CMA-ES 신경진화로 검증하는 실험 코드.

## 빠른 시작

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python numpy numba cma scipy matplotlib pytest
```

```bash
scripts/run_all.sh 1000 3       # 6개 구조 × 3 seed × 1000세대 → 평가 → 리포트 → 뷰어
```

```bash
.venv/bin/python -m http.server 8765 --directory viewer   # http://localhost:8765 에서 인터랙티브 뷰어
```

개별 단계:

```bash
.venv/bin/python -m pneuro.evolve --arch pyr_hebb --gens 500 --seed 0   # 진화 (runs/pyr_hebb_s0/)
.venv/bin/python -m pneuro.evaluate --runs runs --out results            # OOD 평가 → results/eval.json
.venv/bin/python -m pneuro.report --runs runs --results results          # results/report.md + PNG
.venv/bin/python -m pneuro.export --runs runs --results results          # viewer/index.html (단일 파일)
.venv/bin/python -m pytest -q tests
```

## 구성

| 파일 | 내용 |
|---|---|
| `pneuro/constants.py` | 월드·감각·생리·통계 레이아웃 상수 (Numba 컴파일 타임 상수) |
| `pneuro/worlds.py` | Perlin 지형/마찰/장애물→SDF, 온도장(위도+노이즈+고도 감률+계절), 먹이·독성 매핑, 학습/OOD 시나리오 |
| `pneuro/sim.py` | Numba 커널: 5종 신경 코어, 에피소드 시뮬레이션, `prange` 개체군×월드 병렬 배치, 뷰어용 트레이스 |
| `pneuro/models.py` | 구조별 평탄 파라미터 레이아웃, 피라미드 basal 가지의 희소 입력 마스크 |
| `pneuro/evolve.py` | sep-CMA-ES (pycma `CMA_diagonal`) 진화 루프, 검증 세트로 챔피언 선택 |
| `pneuro/evaluate.py` | 학습 분포 + OOD 6종 평가, 적응 속도·생존율·파라미터 효율 지표 |
| `pneuro/report.py` | 정적 리포트(PNG + Markdown) |
| `pneuro/export.py` + `viewer_template.html` | 인터랙티브 뷰어 (환경·개체·신경망 동시 재생 + 결과 차트) |

## 환경

- **지형**: 5옥타브 Perlin 고도(오르막 = 감속·에너지 소모·추위), Perlin 마찰장, 노이즈 임계 장애물 → SDF로 사전계산.
- **기후**: `위도 기울기 + Perlin 노이즈 − 고도 감률 + 전역 오프셋 + 계절 사인파`. 체온은 주변 온도 + 활동열로 이완되고, 쾌적대(±0.35)를 벗어나면 HP 감소, 추우면 대사량 증가.
- **자원**: 색(RGB)·형태로 구분되는 4종 먹이. 에피소드는 가치표 A 또는 반전 B로 50/50 시작하고, 50% 확률로 **생애 중간에 반전**된다. 따라서 고정된 먹이 선호로는 우연 수준을 넘을 수 없고, 생애 안에서 배워야 한다. 진화에는 **커리큘럼**을 쓴다: 처음엔 가치표가 고정(항상 A, 반전 없음)이고, 전체 세대의 60%에 걸쳐 목표 분포(50/50, 반전 50%)로 선형 이행. 고정 가치표에서는 300세대 만에 판별이 학습되지만(독성 비율 ~0.15), 처음부터 50/50이면 디딤돌이 없어 아무 구조도 판별을 못 배웠다. 검증·챔피언 선택은 항상 목표 분포에서. 독성 먹이는 HP와 에너지를 함께 깎고 HP 회복은 느려서, 가리지 않고 먹으면 살아남기 어렵다. 먹이는 일정 지연 후 무작위 위치에 재생.
- **감각**: 9개 레이(SDF 스피어 트레이싱) × [벽 근접, 먹이 근접, R, G, B, 형태] + 국소 [주변온도, 좌우 온도기울기, 전방 경사] + **미각** [직전 틱에 먹은 먹이의 R, G, B, 형태] = 61 외부 입력; 내부 [에너지, HP, 체온, ΔHP, ΔE] = 5. 미각은 1틱 늦게 도착하는 ΔHP와 짝지어져 "무엇을 먹었더니 아팠다"는 연합을 가능하게 한다.
- **행동**: 추력, 회전, **먹기**(>0일 때만 닿은 먹이를 먹음). 자동 섭취였던 v1/v2 초안에서는 독성이 강해지자 "움직이지 않기"가 국소 최적이 되었다.
- **적합도**: `생존틱/T + 0.5 × 실제 획득 에너지` — 인위적 보상 없음.

## 신경 코어

| 구조 | 파라미터 | 설명 |
|---|---:|---|
| `mlp` | 2,283 | 66→24→24→3 tanh 점 뉴런 |
| `mlp_hebb` | 2,452 | `mlp` + `pyr_hebb`와 같은 3요소 헤브 규칙(셀별 신경조절 `m`, `η`, `α`)을 은닉1의 외부 입력 시냅스에 적용. 점 뉴런엔 apical이 없으므로 동시발화 게이트만 없음(`E += h·x`). 가소성 추가 비용 +169 (vs `pyr_hebb` +161) |
| `gru` | 2,883 | 66→GRU(12)→3 |
| `pyr` | 1,331 | 16 피라미드 셀 × 4 basal 가지(각 12개 희소 외부 입력). 가지 0–1: 시그모이드 NMDA형 (Poirazi 2003), 가지 2–3: 비단조 dCaAP형 `exp(-(z-1)^2)` (Gidon 2020). Apical: 내부상태 + 자기 이전 출력(맥락). Soma: `y = σ(B)·(1+β·σ(A))/(1+β)` — basal 없이는 발화 불가, apical 동시입력 시 버스트 (Larkum 2013 BAC) |
| `pyr_hebb` | 1,492 | `pyr` + 3요소 헤브 가소성: `soma·apical > 0.25`인 동시발화 셀만 적격 흔적 `E`를 쌓고, ΔHP/ΔE로부터 나온 신경조절 신호 `m`이 `H += η·m·E`로 basal 시냅스를 생애 중 실시간 수정 (`w_eff = w + α·H`) |
| `pyr_add` | 1,331 | Ablation: 같은 구조지만 soma = σ(basal + apical) (곱셈 게이팅 제거) |

## 2×2 설계

|  | 고정 시냅스 | 헤브 가소성 |
|---|---|---|
| 점 뉴런 | `mlp` | `mlp_hebb` |
| 피라미드 | `pyr` | `pyr_hebb` |

`pyr_hebb`가 이겼을 때 그 이득이 가소성 때문인지(행 효과), 피라미드 구조 때문인지(열 효과), 둘의 상호작용(동시발화 게이트로 가소성을 조절하는 것)인지를 분리한다. `gru`(점 뉴런 + 순환 기억)와 `pyr_add`(곱셈 게이팅 제거)는 추가 대조군.

## 평가 시나리오

| ID | 내용 |
|---|---|
| `reversed_start` | **생애 중 학습 탐침**: 항상 가치표 B(커리큘럼 초기에 고정돼 있던 A의 반대)로 태어나고 반전 없음. 고정 선호만 가진 뇌는 독성 비율이 높은 채로 유지되고, 시간에 따라 떨어지면 경험으로 배운 것 |
| `ood_ice_age` | t=120부터 기온 −0.8 급강하 (학습 범위 밖) |
| `ood_toxic_sparse` | 먹이 1/3 밀도, 재생 2배 느림, 4종 중 3종 독성 (학습에 없던 가치표), 독성 1.25배 |
| `ood_frequent_flip` | 100틱마다 가치표 반전 |
| `ood_novel_mapping` | 학습에 없던 가치 순열 + 중간 반전 |
| `ood_rugged` | 고도 2배, 장애물 20–25%, 고마찰 |
| `ood_combined` | 빙하기 + 희소 고독성 + 험지 동시 |

지표: 적합도, 완전 생존율, T/2 생존율(초기 생존), 독성 섭취 비율, **가치표 변경 후 경과 시간별 독성 비율 곡선**(적응 속도), 실수 감소율 `1 − (75틱 이후 독성 비율)/(첫 50틱 독성 비율)`, kparam당 적합도.

## 뷰어

`viewer/index.html`은 데이터가 내장된 단일 파일. 같은 월드에서 여섯 뇌를 같은 틱으로 전환하며 비교할 수 있다.

- **Ecosystem**: 고도 음영 + 위험 온도만 칠하는 오버레이(쾌적대는 투명), 마찰 레이어, 현재 가치표 기준 독성 표시(✕), 시야 레이(먹이를 본 레이는 그 먹이 색), 궤적, 섭취 펄스(녹=영양, 적=독).
- **Brain**: 피라미드 셀을 해부학적으로 그림 — apical 수상돌기(맥락), soma 삼각형(basal 구동), basal 가지(실선=시그모이드, 점선=dCaAP), 가지 굵기 = |헤브 흔적|, 노란 후광 = BAC 버스트(=가소성 게이트 열림). 셀에 마우스를 올리면 그 셀의 가지로 들어오는 감각 입력이 하이라이트됨. MLP/GRU는 층별 활성(GRU는 업데이트 게이트 링).
- **Timeline**: 에너지/HP/체온(쾌적대·주변온도)/추력 small multiples + 섭취 이벤트 + 반전 시점; 드래그로 탐색. 단축키: Space 재생, ←/→ (Shift = 10틱).
- **Results**: 시나리오별 적합도·생존율 막대, 적응 속도 곡선, 빙하기 생존 곡선, 진화 곡선, 파라미터 효율 표 (hover 툴팁).

## 버전 기록

- **v1** (`archive_v1/`): 독성 피해가 회복으로 쉽게 상쇄되고 가치표가 50/50 무작위라서, 모든 구조가 독성 비율 ~50%(구분 실패). 빙하기(−1.3)에서는 전 구조 전멸.
- **v2**: 독성 HP 피해 + 에너지 손실, 회복 절반, 대사 증가, 먹이 밀도 증가(판단 횟수↑), 미각 입력, 먹기 행동 출력, 가치표 커리큘럼, 빙하기 −0.8, `mlp_hebb` 추가, `reversed_start` 탐침 추가.

v2 결과와 두 구현 비교 리뷰에 대한 적대적 검토: [`docs/REVIEW_v2.md`](docs/REVIEW_v2.md).

> 주의: `cache=True` Numba 커널은 `constants.py`만 바꾸면 재컴파일되지 않는다. 상수를 바꾼 뒤에는 `find pneuro -name '*.nb[ic]' -delete`.

## 성능 (Apple M2 Pro, 10코어)

64개체 × 6월드 × 500틱 = 192k 에이전트-스텝 시뮬레이션이 세대당 ~0.08초. 월드 생성 포함 세대당 0.2–0.4초.
float32 파라미터/상태, `fastmath`(nnan/ninf 제외), `prange` 병렬, 공통난수(같은 세대는 같은 월드), 헤드리스 학습과 렌더링(트레이스→뷰어) 분리.
