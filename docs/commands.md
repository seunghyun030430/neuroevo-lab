# 명령

## 환경 준비 · 검증

```bash
uv sync                       # Python 3.11 + uv.lock 기준 가상환경 동기화
uv run pytest -q              # 전체 테스트
```

## 전체 실험 파이프라인

```bash
scripts/run_all.sh 1000 5     # 전체 구조 × 5 seed × 1000세대 → 평가 → 리포트 → 뷰어
```

## 개별 단계

```bash
uv run python -m pneuro.evolve --arch pyr_hebb --gens 500 --seed 0 --out runs
uv run python -m pneuro.evaluate --runs runs --out results --worlds 64
uv run python -m pneuro.report --runs runs --results results
uv run python -m pneuro.export --runs runs --results results --out viewer/index.html
uv run python -m http.server 8765 --directory viewer
```

## Numba 캐시 초기화

`pneuro/sim.py`가 임포트 시 `constants.py`보다 오래된 캐시를 자동 삭제한다. 강제 초기화가 필요하면 아래를 실행한다.

```bash
find pneuro -name '*.nb[ic]' -delete
```

## 에이전트 스킬

Claude Code에서 반복 절차는 스킬로 호출한다.

```text
/experiment-review results/eval.json
/add-arch <새 아키텍처 이름>
```
