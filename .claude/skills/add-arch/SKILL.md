---
name: add-arch
description: 새 신경 코어 아키텍처를 pneuro에 추가할 때 필요한 6개 파일 변경, 불변식 테스트, Numba 캐시 검증을 안내하고 실행한다.
argument-hint: "<아키텍처 ID>"
disable-model-invocation: true
---

# 새 신경 코어 추가

입력은 `$ARGUMENTS`(새 아키텍처 ID, 예: `pyr_stdp`)다. 규칙 원문은 [.claude/rules/sim-and-models.md](../../rules/sim-and-models.md)를 따른다.

## 변경 체크리스트

1. `pneuro/constants.py`: `ARCH_<NAME>` 상수 추가. 뷰어 트레이스 레이아웃이 바뀌면 `NNEU_MAX`와 주석 갱신.
2. `pneuro/models.py`: `ARCH_IDS`, `DEFAULT_SIZES`, `LABELS`, `_parts` 등록.
3. `pneuro/sim.py`: 스텝 · 배치(`simulate`) · 단일 트레이스(`trace_episode`) 커널 분기 구현. `float32` · `FM` 유지.
4. `pneuro/export.py` · `pneuro/report.py`: `ORDER`(및 `COLORS`) 반영 여부 확인.
5. `scripts/run_all.sh`: 실행 목록 반영.
6. `tests/test_core.py`: `ARCH_IDS` parametrize 자동 포함 확인 + 특화 불변식 테스트(예: 가소성 0일 때 기준 코어와 일치) 추가.

## 검증 순서

```bash
find pneuro -name '*.nb[ic]' -delete
uv run pytest -q
```

- `test_param_layout_is_contiguous`, `test_simulation_is_deterministic`, `test_trace_matches_batch`가 새 구조에서 모두 통과해야 한다.
- `README.md`나 `docs/`에 구조 개수를 하드코딩하지 않는다.
