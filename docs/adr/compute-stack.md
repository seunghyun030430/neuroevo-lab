# 시뮬레이션 연산 스택 전략

- 상태: 채택
- 관련 코드: [src/embodied.py](../../src/embodied.py), [src/genome.py](../../src/genome.py), [viewer/growth.html](../../viewer/growth.html)

## 맥락

다중 개체 내생적 자연선택과 발달 레시피를 탐구하려면 두 가지 상충하는 요구를 동시에 만족해야 한다.

1. 규칙 · 상수 · 발달 수식을 빠르게 고치며 최소 조건을 탐색하는 **반복 속도(iteration speed)**.
2. 수만~수십만 틱과 다수 시드를 돌리고 실시간으로 관찰할 수 있는 **연산 처리량(throughput)**.

## 결정

- **탐색 단계(현재)**: Python + Numba(`@njit`, `float32`, `fastmath`, SoA 배열)로 시뮬레이션 코어를 유지한다. 시각화 프로토타입은 의존성 없는 단일 HTML/Canvas([viewer/growth.html](../../viewer/growth.html))로 분리한다.
- **확장 단계(규칙 확정 후 대규모 · 실시간 60fps 필요 시)**: Rust + `wgpu`(macOS Apple Silicon 네이티브 Metal / WebGPU Compute Shader)로 코어를 이식한다. 필요 시 `PyO3`로 Python 분석 파이프라인과 연결한다.

## 선행연구 근거

- **Shacklett et al. (2023)**, [*An Extensible, Data-Oriented Architecture for High-Performance, Many-World Simulation*](https://doi.org/10.1145/3592427) (*SIGGRAPH 2023*, **Madrona**): 데이터 지향 SoA/ECS 레이아웃과 CPU↔GPU 복사 제거(End-to-End 배치 시뮬레이션)가 멀티에이전트 처리량을 수백 배 끌어올림을 보였다.
- **Tang, Tian, & Ha (2022)**, [*EvoJAX: Hardware-Accelerated Neuroevolution*](https://arxiv.org/abs/2202.05008) (*GECCO 2022*, [DOI](https://doi.org/10.1145/3520304.3528770)): 환경 · 신경망 · 진화를 한 가속기 루프에 통합할 때 병목이 사라짐을 보였다. 다만 동적 개체 탄생/사망과 Apple Silicon(비-CUDA) 환경에서는 제약이 크다.
- **Suarez (2024)**, [*PufferLib: Making Reinforcement Learning Libraries and Environments Play Nice*](https://arxiv.org/abs/2406.12905) (*arXiv:2406.12905*): 네이티브 C/LLVM 수준의 SoA 루프 + 공간 분할만으로 CPU에서 초당 수십만 스텝을 달성하면서 Python 분석 생태계를 유지하는 패턴을 검증했다.

## 단순화와 트레이드오프

- v3 월드의 Numba 단일 스레드 커널(정리 전 태그의 `src/sim.py`)은 `42,445 ticks/s`(15,000틱 = 0.35초)였다. 64개체 이하 최소 조건 탐색에는 충분했다.
- 개체 수가 수천 마리 이상으로 늘어나면 현재 $O(N_{\text{agent}} \cdot N_{\text{food}})$ 탐색을 공간 격자(Spatial Hash Grid)로 바꾸고, Apple Silicon GPU를 활용하는 Rust + `wgpu` 이식을 진행한다.

## 체화 월드 적용

체화 월드([src/embodied.py](../../src/embodied.py))는 처음에 이 결정을 따르지 않았다. 개체마다 Python 루프를 돌며 세포 20개 안팎의 작은 numpy 배열을 다뤘다.

프로파일 결과 시간의 대부분이 계산이 아니라 numpy 호출 고정비였다.

- 개체별 루프: 약 60%
- 전 개체 × 전 먹이 거리 계산: 약 20%
- 출생 시 발생 계산: 6 – 8%
- 실행 스크립트 기록: 약 7%

다음과 같이 바꿨다.

- 틱마다 바뀌는 상태는 월드가 가진 슬롯 배열(SoA)에 둔다
- 한 틱의 감지 · 신경망 · 추진 · 대사 · 손상 · 먹기 · 사망 판정을 Numba 커널 하나(`_tick_kernel`)로 돌린다
- 먹이 감지와 먹기는 감지 반경 이상 크기의 공간 격자로 후보를 찾는다
- `Organism`은 공개 핸들로 남긴다. 살아 있는 동안 상태 필드는 월드 배열을 읽고 쓰는 속성이다
- 이동 거리 · 회전량 · 자손 수 · 이번 틱 사망 · 출생 목록을 월드가 직접 기록한다. 실행 스크립트가 매 틱 개체를 훑지 않는다
- 난수가 필요한 출생과 개체 생성은 Python에 남긴다

틱 의미론은 세 가지가 바뀌었다.

- 먹기: 닿은 먹이 중 아직 남은 가장 낮은 번호를 먹는다. 이전에는 닿은 먹이 중 가장 낮은 번호가 이미 먹혔으면 아무것도 먹지 않았다
- 번식: 이번 틱 사망을 모두 반영한 뒤 목록 순서대로 개체 수 상한까지 출생한다. 이전에는 목록 뒤쪽 개체의 사망이 앞쪽 개체의 번식 판정에 반영되지 않았다
- 손상 사망 난수: 틱마다 개체 수만큼 한 번에 뽑는다

그래서 이전 실행 결과는 비트 단위로 재현되지 않는다. 같은 상태에서 한 틱의 감지 · 신경망 · 이동 · 대사 · 손상은 이전 numpy 식과 일치한다([tests/test_embodied.py](../../tests/test_embodied.py)). 감지는 비트 단위로 같다.

통계 비교(손상 모드, 유전자 작동, seed 20개씩)는 다음과 같다.

- 개체 수가 400에 처음 닿는 시점: 두 엔진이 차이를 보이지 못했다(Mann-Whitney)
- 후반 평균 개체 수: 차이를 보이지 못했다. 다만 새 엔진에서 40000틱까지 초반 병목을 벗어나지 못한 seed가 20개 중 3개였다. 이전 엔진은 0개였다
- 고정 수명 모드: 새 엔진 seed 10개 모두 2000틱 안에 상한에 닿았다. 이전 엔진의 짧은 시험과 같은 양상이다
- 수치 원자료: `results/embodied_engine_check/` (생성물, git 미추적)

속도는 다음과 같다.

- 꽉 찬 개체군(432마리)에서 틱당 약 6.7 ms에서 약 0.8 ms로 줄었다
- 실행 스크립트 포함 40000틱 실행이 약 7분에서 1분 안쪽으로 줄었다(동시 실행 수가 달라 대략치)
- 이 맥은 성능 코어 6개와 효율 코어 4개다. 대량 실행은 6개 동시가 낫다

발생 계산(`develop`)도 Numba로 옮겼다([src/genome.py](../../src/genome.py) `_grow_kernel`).

- 성장 규칙 `W · x + b`는 float64로 순서대로 누적한 뒤 float32로 반올림한다. 이전에는 numpy 행렬곱(BLAS)이었고 누적 순서가 이식 가능하지 않았다
- `tanh`는 float64(libm)로 계산한 뒤 float32로 반올림한다. numpy의 float32 `tanh`는 libm과 가끔 1 ulp 다르다
- 그래서 같은 DNA의 몸 모양은 무작위 DNA 3000개 중 1개만 이전과 달랐다. 세포 상태값은 float32 반올림 수준에서 달라진다
- 컴파일 형태는 Python 참조 구현(`_develop_reference`)과 비트 단위로 같다([tests/test_genome.py](../../tests/test_genome.py))
- 같은 월드 상태에서 비교하면 틱당 약 1.0 ms에서 약 0.65 ms로 줄었다. 이제 틱 커널이 대부분이다

남은 일은 다음과 같다.

- 뷰어 [viewer/world.html](../../viewer/world.html)는 별도 JavaScript 구현이라 위 의미론 변경을 반영하지 않았다
