# 유전자 조절 네트워크(GRN) 기반 2D 격자 발달 레시피

- 상태: 채택 (최소형 15파라미터로 출발)
- 관련 코드: [src/genome.py](../../src/genome.py), [viewer/growth.html](../../viewer/growth.html)

## 맥락

인간 뇌는 약 $10^{14}\text{–}10^{15}$개의 시냅스를 갖지만 게놈 정보량은 1 GB 미만이다. DNA는 시냅스 가중치를 1:1로 저장하지 않고 발달 규칙을 저장한다.

또한 처음부터 `Pyramidal` · `Inhibitory` · `Modulatory` 같은 복잡한 세포 유형을 `enum`으로 고정해 두면, 그런 세포 특성 자체가 구배와 자연선택에서 창발하는지 검증할 수 없다.

## 결정

- 고정된 세포 유형(`enum`)과 미리 붙인 기능 이름표를 모두 제거한다.
- 모든 세포는 동일한 기본 세포로 시작해 연속 상태 `(u, v)` 2개만 갖는다.
- DNA는 단 **15개 실수**로 구성한다: `W (3 × 4 = 12)` + `b (3)`.
  - 입력 4개: 위치 구배(`|gx|`, `gy`)와 4-이웃 평균 상태(`nu`, `nv`).
  - 출력 3개: 분열 판단(`grow`)과 다음 상태(`u`, `v`, `tanh` 포화).
  - `W`는 전사인자 결합 강도(활성 `+` / 억제 `-`), `b`는 신호가 없을 때의 기저 발현값(문턱값)에 대응한다.
- 초기 연결(배선)은 추가 파라미터 없이 인접 세포끼리 `w_ij = u_i * v_j`로 정의한다.
- 추후 장거리 배선이나 신체 공진화가 필요할 때 친화도 행렬 `S = X O X^T`와 연속 형질 차원을 단계적으로 확장한다.

## 선행연구 근거

- **Zador (2019)**, [*A Critique of Pure Learning and What Artificial Neural Networks Can Learn from Animal Brains*](https://doi.org/10.1038/s41467-019-11786-6) (*Nature Communications*): 시냅스 수 대비 유전체 용량 제약인 **유전체 병목(Genomic Bottleneck)**을 정식화했다.
- **Mjolsness, Sharp, & Reinitz (1991)**, [*A Connectionist Model of Development*](https://doi.org/10.1016/s0022-5193(05)80391-1) (*Journal of Theoretical Biology*): 초파리 배아 분절 발달을 `W · x + b`와 S자 활성화 기반 유전자 조절 네트워크로 모델링해 실제 발현 패턴을 재현했다.
- **Wagner (1994)**, [*Evolution of Gene Networks by Gene Duplications*](https://doi.org/10.1073/pnas.91.10.4387) (*PNAS*): 진화발달생물학(Evo-Devo)의 표준 **Wagner GRN 모델**(`s(t+1) = tanh(W · s(t) + b)`)을 정립했다.
- **Mordvintsev, Randazzo, Niklasson, & Levin (2020)**, [*Growing Neural Cellular Automata*](https://doi.org/10.23915/distill.00023) (*Distill*): 2D 격자 위 수정란 1개에서 공유된 국소 규칙으로 형태를 성장·유지하는 NCA 프레임워크를 보였다.
- **Barabási & Barabási (2020)**, [*A Genetic Model of the Connectome*](https://doi.org/10.1016/j.neuron.2019.10.031) (*Neuron*) 및 **Shuvaev, Lachi, Koulakov, & Zador (2024)**, [*Encoding Innate Ability through a Genomic Bottleneck*](https://doi.org/10.1073/pnas.2409160121) (*PNAS*): 저차원 유전자 발현과 친화도 규칙(`B = H(X O X^T)`, `W_ij = g_theta(c_i, c_j)`)으로 전체 커넥톰을 압축 생성하는 수학 모델을 제시했다.

## 단순화와 트레이드오프

- 실제 염기서열(ATCG) · 단백질 접힘 · mRNA 분해 속도 · 세포 이동 · 세포 사멸(apoptosis)은 1단계에서 생략한다.
- 모체 형태형성인자에 해당하는 전역 좌표(`|gx|`, `gy`)를 입력에 포함해 적은 스텝(체화 월드 `BODY_STEPS`) 안에 좌우 대칭과 축 분화가 일어나도록 단순화했다.
- 이 최소형에서 구조적 한계가 드러날 때만 차원(`u, v` 확장), 분해항, 장거리 친화도 행렬 `O`를 하나씩 추가한다.
