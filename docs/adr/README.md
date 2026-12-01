# 설계 결정 기록 (ADR)

프로젝트의 핵심 로직을 왜 이 방식으로 택했는지 주제별로 정리한다. 각 문서는 **맥락 · 결정 · 선행연구 근거 · 단순화(트레이드오프)**로 구성한다.

| 주제 | 핵심 결정 | 주요 근거 |
| --- | --- | --- |
| [내생적 자연선택](endogenous-natural-selection.md) | 단일 개체 CMA-ES 대신 다중 개체 공유 생태계 · 기간 생존 번식 | Yaeger (1994), Stanley et al. (2005), Soros & Stanley (2014), Bredeche et al. (2018) |
| [발달 레시피와 GRN](developmental-grn.md) | 고정 세포 유형 제거, 15파라미터 GRN(`W · x + b`)과 `(u, v)` 최소형 출발 | Mjolsness et al. (1991), Wagner (1994), Zador (2019), Barabási & Barabási (2020), Mordvintsev et al. (2020) |
| [유전과 돌연변이](heredity-and-mutation.md) | 무성 복제 기본 · 자기적응 돌연변이율 `sigma` · 생애 기억 0 초기화(다윈 유전) | Schwefel (1981), Hinton & Nowlan (1987), Ackley & Littman (1991), Stanley & Miikkulainen (2002) |
| [오라클 환경 검증 게이트](oracle-environment-gate.md) | 신경망 진화 전 수동 오라클 대조군으로 생태계 최소 조건 선검증 | [v3 실험 기록](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/docs/experiments/v3.md), [src/oracle.py](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/src/oracle.py) (정리 전 태그) |
| [연산 스택 전략](compute-stack.md) | 탐색 단계는 Python + Numba SoA(체화 월드 포함), 대규모 · 실시간 확장 시 Rust + `wgpu` | Tang et al. (2022), Shacklett et al. (2023), Suarez et al. (2024) |
| [노화: 손상 누적 · 수리 · 분배](aging-damage.md) | 손상 누적 · 수리 투자 · 자손 손상 분배 유전자로 노화 창발을 시험했다가 종결 · 코드 제거 | Ackermann et al. (2007), Stewart et al. (2005), Wang et al. (2010), Proenca et al. (2019), Coelho et al. (2013) |
| [먹이 감각 차단 대조군](food-sensing.md) | 감각 입력 교차 배선(`SENSE_CROSS`) 채택, `SENSE_GAIN` 차단 대조군, `FOOD_PATCHES` 이동하는 덩어리 먹이 | Braitenberg (1984), 학습 이득 주장 전 감각 기준선 확인 원칙([common.md](../../.claude/rules/common.md)) |
| [몸 크기: 세포 수 상한](body-size.md) | 세포 수 상한 제거(`BODY_MAX_CELLS` = 격자 전체), 상한이 크기를 고정하고 분산 · 모양 다양성을 누름, 장기 진화에서 넓고 짧은 몸 · 격자 폭 제약 | 세포 수 상한 비교 실행([scripts/cell_cap_analyze.py](../../scripts/cell_cap_analyze.py)) |
| [생태 상호작용: 포식 · 접촉 · 서식지 분할](ecology-interactions.md) | `PREDATION` · `CONTACT` · `FOOD_SPLIT` · `SENSE_ORG_GAIN` 스위치(기본 꺼짐), 크기 비 포식은 큰 단형으로 수렴 · 분할은 섞임 | Paine (1966), Brooks & Dodson (1965), Tews et al. (2004), Yaeger (1994) |
| [몸 호르몬: 분비 · 이득 조절](body-hormone.md) | 유전자 추가 없는 GasNet식 몸 호르몬(`HORMONE_GAIN`, 기본 꺼짐). 활동 분비는 정적 이득, 상태 분비(`HORMONE_SRC`)는 상태를 따르지만 먹이 성과 이득은 없음 | Husbands et al. (1998), Neal & Timmis (2003), Moioli et al. (2008), Grand et al. (1997) |
| [크기 구조 포식 커널 · 식성 교환관계](trophic-kernel.md) | `PREDATION = 2` 포식 커널 · 처리 시간 · 식성 유전자 `diet`와 `DIET_Q` 교환관계(기본 꺼짐). 커널은 몸 크기 두 군의 공존을 만들지만 먹이 사슬은 아님, 교환관계는 초식으로 수렴 | Loeuille & Loreau (2005), Ackermann & Doebeli (2004), Brännström et al. (2011) |
