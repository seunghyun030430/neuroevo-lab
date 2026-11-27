# 노화: 고정 수명 대신 손상 누적 · 수리 · 손상 분배

- 상태: 실험 중
- 관련 코드: [src/embodied.py](../../src/embodied.py) (`AGING_MODES`, `damage_step`, `repair_rate`, `damage_share`), [src/dev.py](../../src/dev.py) (`DevDNA.lh`)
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

상수 값은 [src/embodied.py](../../src/embodied.py)가 기준이다.

## 선행연구 근거

- **Ackermann et al. (2007)**, [*On the evolutionary origin of aging*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2049046) (*Aging Cell*): 생명 활동으로 손상이 쌓이면, 늙는 부모와 젊어진 자손으로 나뉘는 비대칭 분배가 쉽게 진화함을 모델로 보였다.
- **Stewart et al. (2005)**, [*Aging and death in an organism that reproduces by morphologically symmetric division*](https://pmc.ncbi.nlm.nih.gov/articles/PMC546039) (*PLoS Biology*): 대장균에서 오래된 극을 물려받은 세포의 성장 저하와 사망 증가를 관찰했다.
- **Wang et al. (2010)**, [*Robust growth of Escherichia coli*](https://pmc.ncbi.nlm.nih.gov/articles/PMC2902570) (*Current Biology*): 일정한 환경의 mother machine에서 약 200세대 동안 성장률 감소가 없었다. 사망은 순수 무작위가 아니라 손상 축적의 결과로 해석했다.
- **Proenca et al. (2019)**, [*Cell aging preserves cellular immortality in the presence of lethal levels of damage*](https://pmc.ncbi.nlm.nih.gov/articles/PMC6532838) (*PLoS Biology*): 손상 축적과 비대칭 분배가 평형을 이루면 계통이 불멸을 유지한다. 평형이 깨지면 늙은 계통부터 죽는다. 이 결정의 평형 · 폭주 이분 구조의 근거다.
- **Aguilaniu et al. (2003)**, *Asymmetric inheritance of oxidatively damaged proteins during cytokinesis* (*Science*, [해설](https://rupress.org/jcb/article/160/7/982/33198/How-old-mothers-can-have-young-offspring)): 출아 효모 어미가 산화 손상 단백질을 떠안아 딸이 젊게 시작한다.
- **Coelho et al. (2013)**, [*Fission yeast does not age under favorable conditions, but does so after stress*](https://pubmed.ncbi.nlm.nih.gov/24035542) (*Current Biology*): 분열 효모는 좋은 환경에서 늙지 않는다. 스트레스 뒤 손상 응집체를 물려받은 쪽만 늙는다.
- **Werfel, Ingber & Bar-Yam (2015)**, [*Programmed death is favored by natural selection in spatial systems*](https://link.aps.org/accepted/10.1103/PhysRevLett.114.238103) (*Physical Review Letters*): 국소 자원 고갈이 있는 공간 모델에서는 짧은 수명이 계통에 유리할 수 있다. 패치 먹이 조건과 함께 볼 후속 축이다.

## 1차 결과: 손상 압력 비교

- 조건: 손상 유입 배율(`dmg_scale`) 3단계 × 유전자 작동 · 고정(`lh_inert`) 대조 × seed 10개
- 실행 · 분석: [scripts/embodied_multiseed.py](../../scripts/embodied_multiseed.py), [scripts/embodied_aging_analyze.py](../../scripts/embodied_aging_analyze.py)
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

## 단순화와 트레이드오프

- 손상은 개체 단위 스칼라 하나다. 세포별 손상과 체세포 돌연변이(암)는 다루지 않는다. 세포 단위 얌체화는 후속 B안으로 남긴다.
- 수리 효율 감소 항 `D · (1 − D)`는 손상이 수리 장치까지 망가뜨린다는 가정의 최소형이다. 이 항이 없으면 손상은 항상 평형에 머물러 노화가 생기지 않는다.
- 손상 사망은 확률 사건이다. 같은 seed에서는 결정적이지만, `"damage"` 모드는 다른 모드와 난수 소비가 달라 틱 단위로 직접 비교할 수 없다.
- 뷰어 [viewer/world.html](../../viewer/world.html)에는 아직 반영하지 않았다.
