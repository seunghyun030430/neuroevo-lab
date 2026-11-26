# 설계 (v1–v3 아카이브)

> 단일 개체 에피소드 · 직접 가중치 유전 · CMA-ES 기반의 기존 실험 컨셉 문서다. 새 프로젝트 비전은 [docs/vision.md](../vision.md)를 참고한다.

구체적인 물리 상수 · 채널 크기 · 파라미터 수 · 시나리오 수치는 코드가 기준이다.

- 상수 · 감각 레이아웃: [pneuro/constants.py](../../pneuro/constants.py)
- 신경 코어 구조 · 크기: [pneuro/models.py](../../pneuro/models.py)
- 월드 생성 · OOD 시나리오: [pneuro/worlds.py](../../pneuro/worlds.py)
- 커널 · 배치 시뮬레이션: [pneuro/sim.py](../../pneuro/sim.py)

## 모듈 구성

| 파일 | 역할 |
| --- | --- |
| `pneuro/constants.py` | 월드 · 감각 · 생리 · 통계 레이아웃 상수 (Numba 컴파일 타임 상수) |
| `pneuro/worlds.py` | Perlin 지형 · 마찰 · 장애물 SDF, 온도장, 먹이 가치 배정, 학습 · OOD 시나리오 |
| `pneuro/sim.py` | Numba 커널: 신경 코어, 에피소드 시뮬레이션, `prange` 개체군×월드 배치, 뷰어 트레이스 |
| `pneuro/models.py` | 구조별 평탄 파라미터 레이아웃, 피라미드 basal 가지 희소 입력 마스크 |
| `pneuro/evolve.py` | sep-CMA-ES(`CMA_diagonal`) 진화 루프, 고정 검증 세트 챔피언 선택 |
| `pneuro/evaluate.py` | 학습 분포 + OOD 6종 평가, 적응 속도 · 학습 이득 · 가소성 손상 실험 |
| `pneuro/report.py` | 정적 리포트 생성(`results/report.md` + PNG) |
| `pneuro/export.py` | 단일 파일 인터랙티브 뷰어(`viewer/index.html`) 내보내기 |

## 환경

- **지형**: 다옥타브 Perlin 고도(오르막은 감속 · 에너지 소모 · 기온 하강), 마찰장, 장애물 SDF 사전계산.
- **기후**: 위도 기울기 + Perlin 노이즈 − 고도 감률 + 전역 오프셋 + 계절 사인파. 체온이 쾌적대를 벗어나면 HP 감소, 추위 시 대사 증가.
- **자원**: 색(RGB) · 형태로 구분되는 4종 먹이. 매 생애마다 가치를 무작위 재배정하고(각 종 독성 확률 1/2), 생애 중간에 일정 확률로 다른 배정으로 전환한다. 커리큘럼은 쓰지 않는다([v2 기록](v2.md)).
- **감각**: 다중 레이 SDF 스피어 트레이싱 + 국소 환경 + 직전 틱 미각(외부 입력)과 체내 상태 · `ΔHP` · `ΔE`(내부 입력). 미각과 1틱 뒤 `ΔHP`의 짝으로 독성 연합 학습 경로를 제공한다.
- **행동**: 추력, 회전, 능동 섭취(`eat > 0`일 때만 섭취).
- **적합도**: `생존틱 / T + 0.5 × 실제 획득 에너지`. 인위적 보조 보상 없음.

## 신경 코어와 2×2 설계

|  | 고정 시냅스 | 3요소 헤브 가소성 |
| --- | --- | --- |
| 점 뉴런 | `mlp` | `mlp_hebb` |
| 피라미드 | `pyr` | `pyr_hebb` |

- 주 비교(2×2): 가소성 효과(행), 피라미드 구획 구조 효과(열), 동시발화 게이트와 가소성의 상호작용을 분리한다.
- 추가 대조군: `mlp_small`(피라미드와 파라미터 수를 맞춘 점 뉴런), `pyr_add`(BAC 곱셈 게이팅을 덧셈으로 바꾼 ablation), `gru`(점 뉴런 + 순환 은닉 상태).
- 피라미드 코어는 basal 가지(시그모이드 NMDA형 + 비단조 dCaAP형 `exp(-(z-1)^2)`)와 apical(내부 상태 + 직전 출력)을 분리하고, soma에서 `y = σ(B) · (1 + β · σ(A)) / (1 + β)`로 곱셈 게이팅한다.
- 헤브 코어는 `w_eff = w + α · H`로 생애 중 시냅스를 갱신한다. `pyr_hebb`는 `soma · apical > COINC_TH` 동시발화 게이트를 거치고, `mlp_hebb`는 동시발화 게이트 없이 동일 3요소 규칙을 적용한다.

## 평가 시나리오와 지표

시나리오 정의는 [pneuro/worlds.py](../../pneuro/worlds.py), 지표 계산은 [pneuro/evaluate.py](../../pneuro/evaluate.py).

| ID | 초점 |
| --- | --- |
| `train` | 학습 분포 기준선 |
| `ood_novel_foods` | 진화 중 본 적 없는 색의 먹이 (암기 무력화, 학습 메커니즘 전이 검증) |
| `ood_ice_age` | 중반 급격한 기온 하강 |
| `ood_toxic_sparse` | 희소 먹이 · 느린 재생 · 고독성 비율 |
| `ood_frequent_flip` | 주기적 먹이 가치 재배정 |
| `ood_rugged` | 고기복 · 고장애물 · 고마찰 지형 |
| `ood_combined` | 빙하기 + 희소 고독성 + 험지 동시 |

- 주 학습 지표: 식사 순번별 독성 비율 곡선(`meal_curve`)과 학습 이득 `1 − (7번째 식사 이후 독성 비율) / (1–3번째 식사 독성 비율)`.
- 가소성 손상 실험(lesion): 테스트 시 `alpha = 0`으로 고정해 헤브 경로의 실제 기여를 seed 쌍체로 잰다.

## 뷰어

`viewer/index.html`은 데이터가 내장된 단일 파일이다. 같은 월드 · 같은 틱에서 `pneuro/export.py`의 `ORDER`에 포함된 각 뇌를 전환하며 비교한다.

- **Ecosystem**: 고도 음영, 위험 온도 오버레이, 마찰 레이어, 현재 배정 기준 독성 표시, 시야 레이, 궤적, 섭취 펄스.
- **Brain**: 피라미드 셀(apical · soma · basal 가지 · 헤브 흔적 굵기 · BAC 버스트 후광)과 MLP/GRU 층별 활성.
- **Timeline**: 에너지 · HP · 체온 · 추력 추이와 섭취 · 반전 시점 탐색(`Space`, `←/→`, `Shift+←/→`).
- **Results**: 시나리오별 적합도 · 생존율 · 학습 곡선 · 회복 곡선 · 진화 곡선 · 파라미터 효율 표.

## 성능 설계

- `float32` 파라미터 · 상태, `fastmath`(`nnan`/`ninf` 제외), `prange` 개체군×월드 병렬, 공통난수(CRN), 헤드리스 진화와 트레이스 뷰어 분리.
- `pneuro/sim.py`는 임포트 시 `pneuro/constants.py`보다 오래된 Numba 캐시(`.nbi`/`.nbc`)를 자동 삭제한다.
