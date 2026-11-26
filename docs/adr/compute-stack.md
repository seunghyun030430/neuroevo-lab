# 시뮬레이션 연산 스택 전략

- 상태: 채택
- 관련 코드: [src/sim.py](../../src/sim.py), [viewer/dev.html](../../viewer/dev.html)

## 맥락

다중 개체 내생적 자연선택과 발달 레시피를 탐구하려면 두 가지 상충하는 요구를 동시에 만족해야 한다.

1. 규칙 · 상수 · 발달 수식을 빠르게 고치며 최소 조건을 탐색하는 **반복 속도(iteration speed)**.
2. 수만~수십만 틱과 다수 시드를 돌리고 실시간으로 관찰할 수 있는 **연산 처리량(throughput)**.

## 결정

- **탐색 단계(현재)**: Python + Numba(`@njit`, `float32`, `fastmath`, SoA 배열)로 시뮬레이션 코어를 유지한다. 시각화 프로토타입은 의존성 없는 단일 HTML/Canvas([viewer/dev.html](../../viewer/dev.html))로 분리한다.
- **확장 단계(규칙 확정 후 대규모 · 실시간 60fps 필요 시)**: Rust + `wgpu`(macOS Apple Silicon 네이티브 Metal / WebGPU Compute Shader)로 코어를 이식한다. 필요 시 `PyO3`로 Python 분석 파이프라인과 연결한다.

## 선행연구 근거

- **Shacklett et al. (2023)**, [*An Extensible, Data-Oriented Architecture for High-Performance, Many-World Simulation*](https://doi.org/10.1145/3592427) (*SIGGRAPH 2023*, **Madrona**): 데이터 지향 SoA/ECS 레이아웃과 CPU↔GPU 복사 제거(End-to-End 배치 시뮬레이션)가 멀티에이전트 처리량을 수백 배 끌어올림을 보였다.
- **Tang, Tian, & Ha (2022)**, [*EvoJAX: Hardware-Accelerated Neuroevolution*](https://arxiv.org/abs/2202.05008) (*GECCO 2022*, [DOI](https://doi.org/10.1145/3520304.3528770)): 환경 · 신경망 · 진화를 한 가속기 루프에 통합할 때 병목이 사라짐을 보였다. 다만 동적 개체 탄생/사망과 Apple Silicon(비-CUDA) 환경에서는 제약이 크다.
- **Suarez (2024)**, [*PufferLib: Making Reinforcement Learning Libraries and Environments Play Nice*](https://arxiv.org/abs/2406.12905) (*arXiv:2406.12905*): 네이티브 C/LLVM 수준의 SoA 루프 + 공간 분할만으로 CPU에서 초당 수십만 스텝을 달성하면서 Python 분석 생태계를 유지하는 패턴을 검증했다.

## 단순화와 트레이드오프

- 현재 Numba 단일 스레드 커널([src/sim.py](../../src/sim.py))은 이미 `42,445 ticks/s`(15,000틱 = 0.35초)로, 64개체 이하 최소 조건 탐색에는 충분하다.
- 개체 수가 수천 마리 이상으로 늘어나면 현재 $O(N_{\text{agent}} \cdot N_{\text{food}})$ 탐색을 공간 격자(Spatial Hash Grid)로 바꾸고, Apple Silicon GPU를 활용하는 Rust + `wgpu` 이식을 진행한다.
