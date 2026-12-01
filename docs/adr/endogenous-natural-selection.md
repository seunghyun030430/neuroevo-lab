# 다중 개체 기간 생존 내생적 자연선택

- 상태: 채택
- 관련 코드: [src/embodied.py](../../src/embodied.py). 처음 구현한 v3 월드(`src/sim.py`)는 정리 전 태그 [`archive/pre-diet`](https://github.com/seunghyun030430/neuroevo-lab/tree/archive/pre-diet)에 있다

## 맥락

이전 실험([v3 기록](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/docs/experiments/v3.md))은 단일 개체를 500틱 에피소드에서 평가하고, 명시적 적합도 함수(`S_ALIVE/T + 0.5*S_GAIN`)로 sep-CMA-ES를 돌렸다. 이 방식에서는 어떤 뇌 구조도 생애 내 연합 학습을 진화시키지 못했다.

또한 현실의 생명은 외부 점수판이 아니라 한정된 자원 경쟁과 생존 · 번식 자체로 선택된다.

## 결정

- 외부 적합도 함수와 동기식 세대 교체(CMA-ES)를 제거한다.
- 여러 개체가 같은 2D 월드에서 공유 먹이(`falive`, `ftimer`)를 두고 실시간 경쟁한다.
- **사망**: `hp <= 0` 또는 노화 `age >= MAX_AGE` 시 즉시 제거한다.
- **기간 생존 번식**: 개체가 최소 생존 기간(`age >= MIN_AGE`)을 넘기고 `energy >= REPRO_TH`를 충족하며 번식 대기(`REPRO_CD`)가 끝나면 번식 비용(`REPRO_COST`)을 지불하고 자손을 생성한다. v3 월드의 체력 조건(`REPRO_HP`)은 체화 월드에 없다.
- **환경 변동 시간 척도**: v3 월드는 독성 가치표 반전 주기(`FLIP_PERIOD`)를 학습 시간보다 길고 세대 교체보다 짧게 두었다. 체화 월드에는 아직 먹이 가치 반전이 없다.

## 선행연구 근거

- **Yaeger (1994)**, [*PolyWorld: Life in a New Context*](https://github.com/polyworld/polyworld) (*Artificial Life III*, [논문 링크](https://www.researchgate.net/publication/2448680_Computational_Genetics_Physiology_Metabolism_Neural_Systems_Learning_Vision_and_Behavior_or_PolyWorld_Life_in_a_New_Context)): 다중 개체 2D 공유 생태계에서 에너지 대사 · 사망 · 번식만으로 외부 적합도 없는 자연선택을 구현한 원형이다.
- **Stanley, Bryant, & Miikkulainen (2005)**, [*Real-Time Neuroevolution in the NERO Video Game*](https://doi.org/10.1109/TEVC.2005.856209) (*IEEE TEVC*, **rtNEAT**): 연속 시뮬레이션에서 신생 개체의 조기 도태를 막고 행동·학습 발현 시간을 보장하는 **최소 생존 기간(Minimum Lifetime)** 원리를 제시했다.
- **Soros & Stanley (2014)**, [*Identifying Necessary Conditions for Open-Ended Evolution through the Artificial Life World of Chromaria*](https://doi.org/10.1162/978-0-262-32621-6-ch128) (*ALIFE 14*): 자연선택은 스칼라 극대화가 아니라 생존·번식 임계치인 **최소 기준(Minimal Criterion, MC)**으로 작동함을 보였다.
- **Bredeche, Haasdijk, & Prieto (2018)**, [*Embodied Evolution in Collective Robotics: A Review*](https://doi.org/10.3389/frobt.2018.00012) (*Frontiers in Robotics and AI*): 외생적 적합도 선택과 환경 · 개체 상호작용에서 발생하는 **내생적 선택(endogenous selection)**을 체계화했다.
- **Ackley & Littman (1991)**, [*Interactions between Learning and Evolution*](https://api.semanticscholar.org/CorpusID:268077877) (*Artificial Life II*): 다중 개체 생존 생태계에서 진화와 생애 내 학습의 시너지를 실증했다.

## 단순화와 트레이드오프

- 개체 수 폭발을 막기 위해 고정 수용력 상한(`N_MAX`)을 둔다.
- CMA-ES 대비 고차원 가중치 탐색 속도는 느려지므로, 유전체 압축([발달 레시피와 GRN](developmental-grn.md))과 자기적응 돌연변이([유전과 돌연변이](heredity-and-mutation.md))를 함께 사용한다.
