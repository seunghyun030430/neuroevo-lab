# 공통

## 단일 진실원천 (SSOT)

- 물리 상수 · 감각 채널 · 파라미터 수 · 시나리오 수치는 코드가 기준이다(`pneuro/constants.py`, `pneuro/models.py`, `pneuro/worlds.py`).
- 실험 결과 수치는 생성물이 기준이다(`results/eval.json`, `results/report.md`).
- 같은 수치 · 목록을 문서에 중복 기입하지 않는다. 한 곳에 두고 상대 경로 링크로 가리킨다.
- 규칙이나 문서 구조를 바꾸면 [README.md](../../README.md)의 표가 맞는지 확인한다.

## 작성 위치

- 작업 규칙: `.claude/rules/`
- 세션 훅: `.claude/hooks/` · `.claude/settings.json`
- 반복 절차 스킬: `.claude/skills/`
- 실험 검토 · 설계 결정 기록: `docs/`

## 과학적 해석 · 보고

- seed 수, 평균 ± s.e., 대조군(`mlp_small`, `pyr_add`, 가소성 손상 `alpha=0`) 없이 "이겼다 · 증명했다 · 반증했다"고 쓰지 않는다.
- 오차 범위가 겹치면 "차이를 보이지 못했다" 또는 "지지 실패"로 쓴다.
- 학습 이득을 주장하기 전에 무기억 대조군(`mlp`, `mlp_small`)의 기준선 편향 여부를 먼저 확인한다.
- 근거 없는 원인을 추측으로 단정하지 않는다. 코드와 `results/eval.json` 원자료로 대조한다.

## 검증

- `pneuro/` 또는 `tests/`를 고쳤으면 보고 전에 `uv run pytest -q`를 통과시킨다.
- 테스트를 돌리지 못했으면 이유와 미확인 범위를 명시한다.
