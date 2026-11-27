# 명령

## 환경 준비 · 검증

```bash
uv sync                       # Python 3.11 + uv.lock 기준 가상환경 동기화
uv run pytest -q              # 전체 테스트
```

## 체화 생태계 실행

seed 하나를 돌리고 1000틱마다 개체 기록, 사망 기록을 `seed<N>.json`으로 저장한다.

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 40000 --out results/embodied_run
```

상수를 한 번만 바꿔 돌릴 때는 `--set NAME=VALUE`를 쓴다(예: `--set N_FOOD=900`).

여러 seed는 성능 코어 수만큼 동시에 돌린다.

```bash
seq 0 9 | xargs -P 6 -I{} uv run python scripts/embodied_multiseed.py --seed {} --ticks 40000 --out results/embodied_run
```

## 수렴 분석

```bash
uv run python -m scripts.embodied_multiseed_analyze --dir results/embodied_run
```

## 뷰어

```bash
uv run python -m http.server 8765 --directory viewer
```

뷰어는 별도 JavaScript 구현이다. Python 엔진과 의미론이 다를 수 있다([연산 스택 ADR](adr/compute-stack.md)).
