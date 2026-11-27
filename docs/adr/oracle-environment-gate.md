# 진화 전 오라클 환경 검증 게이트

- 상태: 채택 (검증 통과)
- 관련 코드: v3 월드용 오라클 구현(`src/oracle.py`, `src/sim.py`, `tests/test_sim.py`)은 정리 전 태그 [`archive/pre-diet`](https://github.com/seunghyun030430/neuroevo-lab/tree/archive/pre-diet)에 있다. 체화 월드용 오라클은 아직 없다

## 맥락

이전 실험([v3 기록](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/docs/experiments/v3.md))에서 어떤 신경망도 생애 내 학습을 진화시키지 못했을 때, 원인이 **환경의 선택압 부족**인지 **신경망 · 진화 알고리즘의 탐색 실패**인지 분리하기 어려웠다.

## 결정

- 신경망 진화를 붙이기 전에, 수동으로 최소 학습 규칙을 넣은 기준 개체(`Oracle`)와 비학습 대조군(`Blind` 무차별 섭취, `Fixed` 고정 2종 선호)을 같은 생태계에 투입해 환경 자체를 먼저 검증한다.
- `Oracle` 역시 번식 시 기억을 0으로 초기화(다윈 유전)해 "기억 암기"가 아닌 "생애 내 학습 능력"의 순수 생존 이득만 잰다.
- 아래 조건을 통과한 환경 상수에서만 신경망 진화 실험으로 넘어간다.
  1. 혼합 경쟁(Sympatric)에서 `Oracle` 점유율 80% 이상
  2. 단독 생존(Allopatric)에서 `Oracle`이 대조군보다 유의미하게 높은 생존력 유지
  3. 식사 순번별 독성 비율이 초기 대비 뚜렷하게 하락
  4. 동일 시드 완전 결정성 및 1 run당 2초 미만 실행 속도

## 선행연구 및 실증 근거

- **v3 자체 교훈**([v3 기록](https://github.com/seunghyun030430/neuroevo-lab/blob/archive/pre-diet/docs/experiments/v3.md)): 환경이 학습에 실제 보상을 주는지 오라클 기준으로 먼저 확인하지 않으면, 수천 세대 진화 실패의 원인을 진단할 수 없다.
- **10 seed 실증 결과**(`uv run python -m src.oracle --seeds 10 --T 15000`, `flip = 1200`):
  - 속도: `0.353 s / run` (`42,445 ticks/s`)
  - Sympatric: `Oracle` `100.0%` 점유(`52.1 ± 2.7`마리), `Blind` · `Fixed` 전원 도태(`0.0`마리)
  - Allopatric: `Oracle` `0/10` 멸종(`51.6 ± 2.3`마리), `Blind` · `Fixed` `10/10` 전원 멸종
  - 자원 고갈 창발: 성체 `Oracle`이 영양 먹이를 선점하면서 잔존 먹이의 약 72%가 독성이 되었고, 신생아 `Oracle`은 초기 독성 비율 `0.717`에서 7번째 식사 이후 `0.184`로 독성 섭취를 74% 줄였다.

## 단순화와 트레이드오프

- 오라클은 시야 내 목표 제외와 섭취 무시 규칙으로 구현해 신경망보다 훨씬 단순하다.
- 따라서 오라클 통과는 신경망 학습 성공의 **충분조건이 아니라 필요조건**(환경의 최소 조건 충족)으로 해석한다.
