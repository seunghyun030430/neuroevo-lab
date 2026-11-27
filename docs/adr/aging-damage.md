# 노화: 고정 수명 대신 손상 누적 · 수리 · 손상 분배

- 상태: 종결. 코드는 제거했다. 고정 수명(`MAX_AGE`)만 남긴다
- 재현: 정리 전 태그 [`archive/pre-diet`](https://github.com/seunghyun030430/neuroevo-lab/tree/archive/pre-diet)의 코드와 스크립트
- 관련 코드(태그): `src/embodied.py` (`AGING_MODES`, `damage_step`, `repair_rate`, `damage_share`), `src/dev.py` (`DevDNA.lh`)
- 관련 결정: [내생적 자연선택](endogenous-natural-selection.md)

## 맥락

체화 생태계는 `age >= MAX_AGE`에서 개체를 즉시 제거했다.

이 값은 문서 근거 없는 튜닝 상수다.

cap 수정 후 수렴한 seed에서는 사망의 대부분이 이 규칙에서 나왔다.

고정 수명 아래에서는 수명이 진화할 수 없다. 노화가 왜 생기는지도 관찰할 수 없다.

## 결정

`EmbodiedWorld(aging=...)`로 노화 방식을 고른다.

- `"cutoff"`: 기존 `MAX_AGE` 즉시 사망 규칙. 기본값
- `"damage"`: 수명 상한 없이 손상 `D ∈ [0, 1]`로 생기는 사망
- `"none"`: 수명 상한과 손상이 모두 없는 대조군

기본값은 기존 결과를 그대로 재현한다.

`"damage"` 모드는 다음과 같이 동작한다.

- **손상 유입**: 기본 유입과 활동 유입(`thrust²`)의 합이다. 활동 대사가 산화 손상을 만드는 것을 추상화한다.
- **수리**: `r · D · (1 − D)`만큼 손상을 줄인다. 손상이 쌓일수록 수리 효율도 떨어진다. 유입이 `r / 4`보다 작으면 손상이 안정 평형에 머문다. 유입이 `r / 4`보다 크면 손상이 1로 폭주한다. 그래서 노화 여부가 개체의 활동 수준과 수리 투자에 따라 갈린다.
- **손상의 효과**: 유지비가 늘고 추진 효율이 떨어진다. 매 틱 `D³`에 비례하는 확률로 사망한다.
- **수리 투자 유전자 `lh[0]`**: 수리 용량 `r`을 정한다. 대가로 `r`에 비례하는 에너지를 매 틱 쓴다. 번식에 쓸 에너지와 맞바꾸는 일회용 체세포(disposable soma) 구조다.
- **손상 분배 유전자 `lh[1]`**: 번식할 때 부모 손상 중 자식에게 넘길 비율 `q`를 정한다. 부모에게는 `1 − q`가 남는다. 손상 총량은 보존된다.
- 생애 유전자 두 개는 15개 발달 파라미터 밖에 둔다. 돌연변이는 같은 자기적응 `sigma`로 함께 받는다.
- `lh`는 `W` · `b` · `sigma` 다음에 생성하고 변이시킨다. 그래서 기존 seed의 몸과 계통이 바뀌지 않는다.

상수 값은 태그 시점의 `src/embodied.py`가 기준이다.

## 선행연구 근거

- **Ackermann et al. (2007)**, [*On the evolutionary origin of aging*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2049046) (*Aging Cell*): 생명 활동으로 손상이 쌓이면, 늙는 부모와 젊어진 자손으로 나뉘는 비대칭 분배가 쉽게 진화함을 모델로 보였다.
- **Stewart et al. (2005)**, [*Aging and death in an organism that reproduces by morphologically symmetric division*](https://pmc.ncbi.nlm.nih.gov/articles/PMC546039) (*PLoS Biology*): 대장균에서 오래된 극을 물려받은 세포의 성장 저하와 사망 증가를 관찰했다.
- **Wang et al. (2010)**, [*Robust growth of Escherichia coli*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2902570) (*Current Biology*): 일정한 환경의 mother machine에서 약 200세대 동안 성장률 감소가 없었다. 사망은 순수 무작위가 아니라 손상 축적의 결과로 해석했다.
- **Proenca et al. (2019)**, [*Cell aging preserves cellular immortality in the presence of lethal levels of damage*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6532838) (*PLoS Biology*): 손상 축적과 비대칭 분배가 평형을 이루면 계통이 불멸을 유지한다. 평형이 깨지면 늙은 계통부터 죽는다. 이 결정의 평형 · 폭주 이분 구조의 근거다.
- **Aguilaniu et al. (2003)**, *Asymmetric inheritance of oxidatively damaged proteins during cytokinesis* (*Science*, [해설](https://rupress.org/jcb/article/160/7/982/33198/How-old-mothers-can-have-young-offspring)): 출아 효모 어미가 산화 손상 단백질을 떠안아 딸이 젊게 시작한다.
- **Coelho et al. (2013)**, [*Fission yeast does not age under favorable conditions, but does so after stress*](https://pubmed.ncbi.nlm.nih.gov/24035542) (*Current Biology*): 분열 효모는 좋은 환경에서 늙지 않는다. 스트레스 뒤 손상 응집체를 물려받은 쪽만 늙는다.
- **Chao (2010)**, [*A model for damage load and its implications for the evolution of bacterial aging*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2928801) (*PLoS Genetics*): 비대칭 분배의 이득은 손상이 분열 속도를 늦춰 적합도 분산을 키우는 데서 나온다. 손상 유입이 임계값보다 낮으면 세균은 늙지 않는다.
- **Clegg, Dyson & Kreft (2014)**, [*Repair rather than segregation of damage is the optimal unicellular aging strategy*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4243282) (*BMC Biology*): 수리가 대개 최적이다. 분배는 손상 유입이 크고, 손상이 독성이 있고, 수리 효율이 낮을 때만 수리와 함께 이득이 된다.
- **Vedel et al. (2016)**, [*Asymmetric damage segregation constitutes an emergent population-level stress response*](https://swh.princeton.edu/~akosmrlj/pdf/2016_Vedel_CellSystems.pdf) (*Cell Systems*): 손상이 적은 세포가 더 빨리 분열하는 되먹임 때문에 비대칭 분배의 이득이 스트레스와 함께 커진다.
- **Biba, Wolf, Koonin & Rochman (2023)**, [*Unicellular life balances asymmetric allocation and repair of somatic damage*](https://www.biorxiv.org/content/10.1101/2023.11.21.568103) (bioRxiv 예비 논문): 외부 사망률이 낮으면 수리, 높으면 비대칭 분배가 유리하다.
- **Abrams (1993)**, [*Does increased mortality favor the evolution of more rapid senescence?*](https://academic.oup.com/evolut/article/47/3/877/6869851) (*Evolution*): 외부 사망률의 효과는 밀도 의존이 어디에 걸리는지에 달렸다. 밀도 의존이 번식에 걸리면 Williams 가설이 성립한다.
- **Neher (2013)**, [*Genetic draft, selective interference, and population genetics of rapid adaptation*](https://arxiv.org/abs/1302.1148) (*Annual Review of Ecology, Evolution, and Systematics*): 연결된 자리의 선택이 표류처럼 작용해 중립 다양성을 줄이고 선택 효율을 떨어뜨린다(유전적 편승, Hill-Robertson 간섭).
- **Werfel, Ingber & Bar-Yam (2015)**, [*Programmed death is favored by natural selection in spatial systems*](https://link.aps.org/accepted/10.1103/PhysRevLett.114.238103) (*Physical Review Letters*): 국소 자원 고갈이 있는 공간 모델에서는 짧은 수명이 계통에 유리할 수 있다. 패치 먹이 조건과 함께 볼 후속 축이다.

## 1차 결과: 손상 압력 비교

- 조건: 손상 유입 배율(`dmg_scale`) 3단계 × 유전자 작동 · 고정(`lh_inert`) 대조 × seed 10개
- 실행 · 분석: [scripts/embodied_multiseed.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/scripts/embodied_multiseed.py), [scripts/embodied_aging_analyze.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/scripts/embodied_aging_analyze.py)
- 수치 원자료: `results/embodied_aging_stress/summary.json` (생성물, git 미추적)

나이에 따른 사망률 상승은 나타났다.

그 기울기는 손상 압력이 클수록 커졌다.

유전자를 고정한 대조군도 같은 기울기를 보였다. 이 상승은 진화한 전략이 아니라 손상 역학 자체에서 나왔다.

수리 투자와 손상 분배 유전자는 표류 대조군과 차이를 보이지 못했다. 선택 기울기도 0과 구분되지 않았다.

손상 폭주(`D > 0.5`)로 죽는 개체는 드물었다.

이 매개변수에서 두 유전자는 사실상 중립이다. 비대칭 분배 진화 가설은 지지 실패다.

## 2차 결과: 수리 비용 비교

- 조건: `REPAIR_COST` 3단계 × 유전자 작동 · 고정 대조 × seed 10개. 손상 압력은 1배
- 중간 단계(`0.1`)는 1차 결과의 `s1.0` 실행을 재사용한다
- 수치 원자료: `results/embodied_aging_cost/summary.json` (생성물, git 미추적)

손상 위험을 키운 설정(`DMG_HAZARD_EXP=2`, 수리 비용 상향)은 짧은 시험에서 개체군이 최저선으로 붕괴했다. 그래서 수리 비용만 바꿔 최적 수리량을 옮겼다.

수리가 쌀 때(`0.02`) 수리 유전자는 대조군보다 높아졌다. 오차 범위는 겹치지 않았다. 다만 6개 비교의 다중 비교 보정을 넘지 못한다.

수리가 비쌀 때(`0.15`) 수리 유전자가 내려간다는 예측은 지지 실패다.

수리 비용이 낮으면 나이별 사망률 기울기가 0 근처로 사라졌다. 유전자 고정 대조군도 같았다. 노화 소멸은 진화한 수리 전략이 아니라 비용 조건에서 나왔다.

손상 분배 유전자는 세 비용 모두에서 표류와 차이를 보이지 못했다.

## 3차 결과: 1:1 경쟁 실험

진화 실행의 무효 결과가 선택 부재 때문인지 표류 때문인지 가르려고, 미생물 진화 실험의 경쟁 실험 방식을 썼다.

- 조건: 손상 모드 burn-in 뒤 살아 있는 개체를 무작위로 반씩 나눈다. 한쪽은 대조 유전자, 다른 쪽은 기준 유전자(수리 · 분배 모두 중간값)를 받는다
- 생애 유전자는 돌연변이 없이 물려준다(`lh_frozen`). 몸은 계속 진화한다
- 대조: 중립 표지(원시값 `1e-3` 차이), 분배 낮음 · 높음, 수리 낮음 · 높음 × seed 10개
- 지표: `logit(A 비율)`의 기울기를 선택 계수로 쓰고, 중립 표지와 Welch t로 비교한다
- 실행 · 분석: [scripts/embodied_aging_compete.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/scripts/embodied_aging_compete.py), [scripts/embodied_aging_compete_analyze.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/scripts/embodied_aging_compete_analyze.py)
- 수치 원자료: `results/embodied_aging_compete/summary.json` (생성물, git 미추적)

손상 압력 1배에서는 두 유전자가 중립이 아니었다.

- 수리 낮음: 중립 표지보다 선택 계수가 낮았다. 4개 비교의 다중 비교 보정을 넘었다. 10개 seed 중 8개에서 사라졌다
- 수리 높음: 중립 표지보다 높은 경향을 보였다. 오차 범위가 겹쳐 차이를 보이지 못했다
- 부모가 손상을 떠안는 분배(자식 몫 약 0.1): 중립 표지보다 불리했다. 다중 비교 보정을 넘었다
- 자식에게 손상을 넘기는 분배(자식 몫 약 0.9): 중립 표지와 차이를 보이지 못했다

비대칭 분배 진화 가설의 예측과 반대 방향이다. 이 월드에서는 부모가 손상을 떠안는 쪽이 불리했다.

원인은 아직 확인하지 않았다. 후보는 다음과 같다.

- 번식을 반복하는 부모에게 손상이 쌓여 이후 번식이 줄어든다
- 어린 개체의 사망은 손상보다 굶주림에서 주로 나와, 깨끗한 자식의 이득이 작다

중립 표지의 최종 비율이 seed마다 0.10에서 1.00까지 흩어졌다. 약 23세대 동안의 표류가 개체 수 상한(약 430)으로 예상하는 것보다 훨씬 크다. 유효 개체군 크기가 실제 개체 수보다 작다.

진화 실행에서 수리 유전자가 오르지 않은 이유의 후보는 다음과 같다. 둘 다 아직 검증하지 않은 가설이다.

- 무성 번식이라 생애 유전자가 몸 계통의 확산에 끌려가는 유전적 편승(genetic draft)
- 한 번의 돌연변이 폭이 작아 선택 계수가 표류를 넘지 못하는 구간

손상 압력 2배 조건은 해석할 수 없다. burn-in 15000틱 시점에 10개 seed 중 7개가 최저 개체 수(`N_MIN`) 근처였다. 경쟁 중에도 두 유형이 함께 사라지고 무작위 개체가 자리를 채웠다.

## 4차 결과: 유전적 편승 검증

생애 유전자가 몸 계통에 끌려가는지 보려고 연결을 끊는 조건을 넣었다.

- `lh_shuffle`: 100틱마다 살아 있는 개체 사이에서 생애 유전자를 무작위로 맞바꾼다. 각 유전자 사본은 여전히 지닌 개체의 번식으로만 늘어난다
- 조건: 연결 · 섞음 × 유전자 작동 · 고정 대조 × seed 10개. 손상 압력 1배, 40000틱
- 유전자 고정 대조는 섞어도 몸의 궤적이 연결 조건과 같다. 섞는 데 별도 난수를 쓰기 때문이다
- 수치 원자료: `results/embodied_aging_draft/summary.json` (생성물, git 미추적)

연결된 상태에서 중립 유전자의 개체군 내 다양성은 섞은 상태의 약 3분의 1이었다. 몸 계통의 확산이 생애 유전자 변이를 쓸어낸다. 편승 자체는 있다.

그러나 편승이 수리 유전자의 상승을 가렸다는 가설은 지지 실패다.

연결을 끊어도 수리 유전자는 오르지 않았다. 대조군보다 낮아졌다. 이 차이는 4개 비교의 다중 비교 보정을 넘었다. 연결 조건에서도 같은 크기로 낮아졌지만 seed 간 편차가 커서 차이를 보이지 못했다.

편승은 방향을 숨긴 것이 아니라 잡음을 키웠다.

손상 분배 유전자는 섞어도 대조군과 차이를 보이지 못했다.

수리 결과를 경쟁 실험과 함께 보면 수리 비용 `0.1`에서 최적 수리량이 중간값보다 낮은 내부 최적점이 있다는 해석이 가능하다. 수리 낮음(최대의 약 0.1)이 중간값에 진 결과와 맞는다. 수리 높음이 이긴 경향과는 맞지 않지만, 그 경향은 유의하지 않았다. 중간값 근처 경쟁으로 확인해야 하는 가설이다.

섞은 조건의 선택 기울기는 해석하지 않는다. 유전자가 생애 중 다른 몸으로 옮겨 가 자손 수와 짝이 맞지 않기 때문이다.

## 5차: 메커니즘 분석

- 분석: [scripts/embodied_aging_mechanism.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/scripts/embodied_aging_mechanism.py)
- 수치 원자료: `results/embodied_aging_draft/mechanism.json` (생성물, git 미추적)

손상 압력 1배 연결 조건에서 다음을 확인했다.

- **사망 원인**: 대부분이 굶주림이다. 손상 사망은 약 5분의 1이다. 번식 나이 전 사망은 드물다
- **유효 개체군 크기**: 중립 표지의 표류로 추정한 값이 실제 개체 수의 약 5분의 1이다
- **수리의 에너지 지형**: 수리 최대의 0.1로 낮추면 유지비 증가가 에너지 잉여의 큰 몫을 먹는다. 중간값 근처에서 0.44로 옮기는 차이는 에너지 잉여의 약 1%다. 이 크기는 `1 / Ne`와 비슷해 선택이 표류를 넘기 어려운 준중립 구간이다
- **번식 가치**: 번식 직후 부모의 남은 기대 자손 수가 신생 개체의 기대 자손 수보다 약 20 – 30% 크다

에너지 유지비만으로 계산한 최적 수리량은 중간값보다 높다. 진화한 수리 유전자가 중간값 아래로 내려간 방향은 이 계산으로 설명되지 않는다. 추진력 감소, 손상 사망에 의한 세대 교체 같은 다른 항이 남는다.

## 종합

경쟁 실험의 큰 효과와 진화 실행의 무효 결과는 모순이 아니다.

- 수리 지형은 낮은 쪽에서 가파르고 중간값 근처에서 평평하다. 경쟁 실험은 가파른 쪽을 쟀고, 진화는 평평한 쪽에서 움직였다
- 평평한 구간의 선택은 작은 유효 개체군과 유전적 편승에 묻힌다
- 사망 대부분이 굶주림이다. 외부 사망률이 높은 조건에 가깝다. Williams 가설과 Biba et al.의 결과에 따르면 이 조건은 수리 투자의 가치를 낮춘다. 개체 수 상한이 번식을 막는 밀도 의존이라 Abrams의 조건에서도 이 예측이 성립하는 쪽이다

손상 분배의 방향이 Ackermann 모델과 반대인 것은 번식 가치 차이로 설명할 수 있다.

- Ackermann 모델은 대등한 두 세포로 나뉘는 분열을 가정한다
- 이 월드의 번식은 부모가 작은 자식을 내보내는 출아형이다. 부모의 번식 가치가 자식보다 크다
- 번식 가치가 큰 쪽에 손상을 남기는 분배(부모가 떠안음)가 불리한 것은 이 차이와 맞는다
- 이 월드에서는 손상이 번식 속도를 직접 늦추지 않는다. Chao와 Vedel et al.이 본 비대칭 분배의 이득 경로가 약하다

## 방향

노화 축은 여기서 1차 종결한다.

- 기본값 `"cutoff"`만 남기고 손상 모드와 생애 유전자 코드는 제거했다(정리 전 태그에서 재현)
- 노화를 다시 열 때 첫 실험은 대등 분열(부모와 자식이 에너지를 반씩 나눔)이다. 번식 가치 설명이 맞다면 부모가 손상을 떠안는 분배의 불리함이 사라져야 한다
- 그다음 후보는 외부 사망률 경사(Biba et al. 예측)와 손상이 번식을 늦추는 조건(Vedel et al. 예측)이다

본선에 넘기는 교훈은 다음과 같다.

- 몸 · 이동 외 형질의 유전자는 같은 편승과 작은 유효 개체군을 겪는다. 뇌 가소성 유전자도 예외가 아니다
- 가소성 진화 전에 유전자 재조합(유성 생식이나 수평 전달)으로 연결을 끊는 장치를 검토한다
- 큰 효과를 재는 경쟁 실험과 중립 표지 대조를 표준 측정 도구로 쓴다

## 단순화와 트레이드오프

- 손상은 개체 단위 스칼라 하나다. 세포별 손상과 체세포 돌연변이(암)는 다루지 않는다. 세포 단위 얌체화는 후속 B안으로 남긴다.
- 수리 효율 감소 항 `D · (1 − D)`는 손상이 수리 장치까지 망가뜨린다는 가정의 최소형이다. 이 항이 없으면 손상은 항상 평형에 머물러 노화가 생기지 않는다.
- 손상 사망은 확률 사건이다. 같은 seed에서는 결정적이지만, `"damage"` 모드는 다른 모드와 난수 소비가 달라 틱 단위로 직접 비교할 수 없다.
- 뷰어 [viewer/world.html](../../viewer/world.html)에는 아직 반영하지 않았다.
