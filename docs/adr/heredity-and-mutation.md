# 유전 · 돌연변이 · 다윈 초기화 규칙

- 상태: 채택
- 관련 코드: [src/genome.py](../../src/genome.py), [src/embodied.py](../../src/embodied.py)

## 맥락

CMA-ES를 제거하고 개체 단위 자연선택으로 전환하면, 번식 시 유전자를 어떻게 복사·변이시키고 생애 중 학습한 기억을 어떻게 처리할지가 진화 가능성을 직접 좌우한다.

## 결정

- **무성 번식 기본**: 고정/발달 신경망에서 1단계 기본 번식은 복제 + 돌연변이로 둔다. 유성 교차는 추후 동종·근접 짝짓기와 셀 단위 교차로 별도 실험한다.
- **자기적응 돌연변이율(`sigma`)**: 각 개체 DNA에 변이 폭 `sigma`를 포함하고 번식 시 로그-정규 분포(`sigma' = clip(sigma * exp(tau * N(0, 1)))`)로 함께 진화시킨다.
- **희소 가우시안 변이**: 번식마다 전체 파라미터를 흔들지 않고 일부 비율(`p_mut`)만 변이시켜 기존 생존 기능을 보존하면서 점진적으로 탐색한다.
- **발생 밖 형질**: 식성(`Genome.diet`)은 15파라미터 레시피 밖의 생태 형질이다. 같은 `p_mut` · `sigma`로 변이한다. 교환관계가 꺼져 있으면 중립 표지다([포식 커널](trophic-kernel.md)).
- **다윈 유전(생애 기억 0 초기화)**: 번식 시 유전자(발달 레시피 · 가소성 규칙)만 물려주고, 부모가 생애 중 축적한 기억(`mem`, 헤브 흔적)은 자손 탄생 시 0으로 초기화한다. 체화 월드에는 아직 가소성이 없다. 지금 생애 중 쌓이는 상태(에너지 외 몸 호르몬 수준 등)는 자손에서 0으로 시작한다.

## 선행연구 근거

- **Montana & Davis (1989)**, [*Training Feedforward Neural Networks Using Genetic Algorithms*](https://www.ijcai.org/Proceedings/89-1/Papers/121.pdf) (*IJCAI-89*) 및 **Stanley & Miikkulainen (2002)**, [*Evolving Neural Networks through Augmenting Topologies*](https://doi.org/10.1162/106365602320169811) (*Evolutionary Computation*, **NEAT**): 독립 진화한 신경망의 단순 원소별 교차는 은닉 뉴런 순서 불일치(**Competing Conventions / Permutation Problem**)로 자손 기능을 파괴한다.
- **Beyer & Schwefel (2002)**, [*Evolution Strategies: A Comprehensive Introduction*](https://doi.org/10.1023/A:1015059928466) (*Natural Computing*): 전역 스케줄러 없이 개체별 `sigma`를 로그-정규 변이시키는 자기적응 전략이 환경 변화 속도에 맞춰 탐색 폭을 스스로 조절함을 보였다.
- **Hinton & Nowlan (1987)**, [*How Learning Can Guide Evolution*](https://www.cs.toronto.edu/~hinton/absps/learnrg.pdf) (*Complex Systems*) 및 **Ackley & Littman (1991)**, [*Interactions between Learning and Evolution*](https://api.semanticscholar.org/CorpusID:268077877) (*Artificial Life II*): 생애 학습 결과를 직접 유전하지 않아도(다윈 유전), 학습 능력이 적합도 지형을 완화해 진화를 이끄는 **볼드윈 효과(Baldwin Effect)**가 작동한다.
- **Soltoggio et al. (2008)**, [*Evolutionary Advantages of Neuromodulated Plasticity in Dynamic, Reward-Based Scenarios*](https://repository.lboro.ac.uk/articles/journal_contribution/Evolutionary_advantages_of_neuromodulated_plasticity_in_dynamic_reward-based_scenarios/9403985) (*ALIFE XI*): 초기 가중치·가소성 규칙만 유전하고 생애 중 신경조절 헤브 가소성으로 동적 보상에 적응하는 구조를 실증했다.

## 단순화와 트레이드오프

- 무성 번식은 유전적 재조합을 통한 빠른 형질 결합을 포기하는 대신 파괴적 교차 위험을 없앤다.
- 라마르크 유전(생애 흔적 일부 유전)은 추후 환경 변동 주기에 따른 대조 실험 축으로만 열어둔다.
