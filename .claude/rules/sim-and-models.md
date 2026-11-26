---
paths:
  - "pneuro/constants.py"
  - "pneuro/sim.py"
  - "pneuro/models.py"
  - "pneuro/worlds.py"
---

# 시뮬레이터 · 신경 코어

## Numba 캐시

- `pneuro/constants.py`는 Numba 컴파일 타임 상수다. `cache=True` 커널은 상수만 바뀌면 자동 재컴파일되지 않는다.
- `pneuro/sim.py` 임포트 시 `constants.py`보다 오래된 `.nbi`/`.nbc`를 자동 삭제하는 가드를 유지한다.
- 캐시 의심이 있으면 수동으로 `find pneuro -name '*.nb[ic]' -delete` 후 `uv run pytest -q`를 돌린다.

## 수치 · 결정성

- 파라미터와 상태 배열은 `float32`, `fastmath`는 `nnan`/`ninf`를 제외한 집합(`FM`)을 유지한다.
- 같은 입력 · 같은 월드 시드에서 배치(`simulate`)와 단일 트레이스(`trace_episode`) 결과가 일치해야 한다.
- `test_simulation_is_deterministic`, `test_trace_matches_batch`가 깨지면 병합하지 않는다.

## 새 신경 코어 추가 체크리스트

아래 6곳을 빠짐없이 맞춘다.

1. `pneuro/constants.py`: `ARCH_*` 상수, 필요 시 `NNEU_MAX` 및 트레이스 레이아웃 주석
2. `pneuro/models.py`: `ARCH_IDS`, `DEFAULT_SIZES`, `LABELS`, `_parts`
3. `pneuro/sim.py`: 스텝 · 배치 · 트레이스 커널 분기
4. `pneuro/export.py`: `ORDER` (뷰어 포함 여부)
5. `scripts/run_all.sh`: 실행 대상 아키텍처 목록
6. `tests/test_core.py`: 레이아웃 · 결정성 · 특화 불변식 테스트
