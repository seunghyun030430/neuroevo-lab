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

## 먹이 감각 차단 대조군

`--set SENSE_GAIN=0`은 처음부터 감각 없이 진화시킨다(만성). `--sense-off-at TICK`은 그 틱부터 감각을 끊는다(급성).

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 45000 --snap 500 --out results/sense_ablation_x/normal
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 45000 --snap 500 --out results/sense_ablation_x/acute --sense-off-at 40001
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 45000 --snap 500 --out results/sense_ablation_x/chronic --set SENSE_GAIN=0
uv run python scripts/sense_ablation_analyze.py --dir results/sense_ablation_x
```

덩어리 먹이는 세 실행에 `--set FOOD_PATCHES=8`을 더하고 `--out`을 `results/sense_ablation_patch8_x/...`로 바꾼다.

이전 같은 쪽 감각 배선은 `--set SENSE_CROSS=0`으로 재현한다.

## 고립 주성 검정

진화한 유전체를 먹이 하나 옆에 두고 감각 켬 · 끔 회전 · 섭취를 비교한다. `--gain -1`은 신호 부호를 뒤집는다.

```bash
uv run python scripts/taxis_assay.py --runs results/sense_ablation_x results/sense_ablation_patch8_x
```

## 세포 수 상한 비교

`--set BODY_MAX_CELLS=N`으로 몸 세포 수 상한을 바꾼다. `81`은 9×9 격자 전체라 사실상 상한이 없다.

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 45000 --snap 1000 --out results/cell_cap/uniform/cap81 --set BODY_MAX_CELLS=81
uv run python scripts/cell_cap_analyze.py --dir results/cell_cap
```

덩어리 먹이는 `--set FOOD_PATCHES=8`을 더하고 `--out`을 `results/cell_cap/patch8/capN`으로 바꾼다.

장기 진화 결과의 몸 · 행동 패턴은 따로 본다.

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 120000 --snap 2000 --out results/evo_free/uniform
uv run python scripts/body_pattern_analyze.py --dir results/evo_free/uniform
```

## 생태 상호작용

포식 · 접촉 · 서식지 분할 · 개체 감각은 `--set`으로 켠다. 포식은 접촉과 함께 켠다.

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 60000 --snap 2000 --out results/ecology/pred_sense --set CONTACT=1 --set PREDATION=1 --set SENSE_ORG_GAIN=1.0
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 60000 --snap 2000 --out results/ecology/split --set FOOD_PATCHES=8 --set FOOD_SPLIT=1
uv run python scripts/ecology_analyze.py --dir results/ecology
```

기준 조건은 `--out results/ecology/base`로 `--set` 없이 돌린다.

## 수렴 분석

```bash
uv run python -m scripts.embodied_multiseed_analyze --dir results/embodied_run
```

## 뷰어

```bash
uv run python -m http.server 8765 --directory viewer
```

뷰어는 별도 JavaScript 구현이다. Python 엔진과 의미론이 다를 수 있다([연산 스택 ADR](adr/compute-stack.md)).
