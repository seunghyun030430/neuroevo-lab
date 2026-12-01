# 명령

## 환경 준비 · 검증

```bash
uv sync                       # Python 3.11 + uv.lock 기준 가상환경 동기화
uv run pytest -q              # 전체 테스트
```

## 체화 생태계 실행

seed 하나를 돌리고 1000틱마다 개체 기록, 사망 기록을 xz 압축 JSON `seed<N>.json.xz`로 저장한다. 분석 스크립트는 압축 · 비압축 파일을 모두 읽는다([scripts/runio.py](../scripts/runio.py)).

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 40000 --out results/embodied_run
```

상수를 한 번만 바꿔 돌릴 때는 `--set NAME=VALUE`를 쓴다(예: `--set N_FOOD=900`).

여러 seed는 성능 코어 수만큼 동시에 돌린다.

```bash
seq 0 9 | xargs -P 6 -I{} uv run python scripts/embodied_multiseed.py --seed {} --ticks 40000 --out results/embodied_run
```

## 기능 스위치 · 실험 파일

먹이 배치 · 먹이 감각 · 감각 배선 · 개체 감각 · 접촉 · 포식 · 식성 교환 · 호르몬 · 세포 상한은 `--feature 기능=변형`으로 켜고 끈다. 목록과 각 변형이 정하는 상수는 [src/features.py](../src/features.py)가 기준이다.

```bash
uv run python scripts/embodied_multiseed.py --list-features
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 50000 --out results/try --feature food=patch --feature hormone=meal
```

고르지 않은 기능은 기본 변형(기본 세계)을 따른다. `--set`은 기능 다음에 적용되어 세부 수치를 바꾼다(예: `--feature food=patch --set FOOD_PATCHES=4`). 실행 기록 `meta.features`에 고른 변형이 남는다.

여러 조건 × seed는 `experiments/*.toml`에 적고 한 번에 돌린다. 파일 형식은 [scripts/run_experiment.py](../scripts/run_experiment.py) 첫머리에 있다. `[axes]`는 기능 변형의 모든 조합을, `[conditions.이름]`은 이름 붙인 조건을 만든다. 이미 있는 seed 파일은 건너뛰므로 중단 · 확장 후 다시 실행하면 이어서 돈다.

```bash
uv run python scripts/run_experiment.py experiments/hormone_grid.toml --dry-run
uv run python scripts/run_experiment.py experiments/hormone_grid.toml -j 6
```

[experiments/ecology.toml](../experiments/ecology.toml)은 기존 생태 상호작용 실험의 조건을 그대로 적은 예다.

크기 구조 포식 커널 실험과 분석은 다음과 같다([ADR](adr/trophic-kernel.md)).

```bash
uv run python scripts/run_experiment.py experiments/trophic.toml -j 6
uv run python scripts/trophic_analyze.py --dir results/trophic --late 100000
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

`--set BODY_MAX_CELLS=N`으로 몸 세포 수 상한을 바꾼다. `81`은 9×9 격자 전체라 사실상 상한이 없다. 실제 최대 크기는 발달 스텝(`BODY_STEPS`)이 정한다.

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

## 몸 호르몬

`--set HORMONE_GAIN=0.5`로 켠다. `--switch-at TICK NAME=VALUE`는 그 틱부터 상수를 바꾼다(급성 차단 · 고정).

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 55000 --snap 1000 --out results/hormone/uniform/on --set HORMONE_GAIN=0.5
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 55000 --snap 1000 --out results/hormone/uniform/acute_off --set HORMONE_GAIN=0.5 --switch-at 50001 HORMONE_GAIN=0.0
uv run python scripts/hormone_analyze.py --dir results/hormone/uniform
```

끔은 `--set` 없이 `off`로, 고정은 `--set HORMONE_FIX=<수준>`으로 돌린다.

상태 구동 분비는 `--set HORMONE_SRC=1`(배고픔) 또는 `2`(식사)를 더한다. 행동 검정은 진화한 개체군을 동적 · 멍에 · 고정 · 끔 조건으로 다시 돌린다.

```bash
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 50000 --snap 1000 --out results/hormone_state/patch8/meal_on --set HORMONE_GAIN=0.5 --set HORMONE_SRC=2 --set HORMONE_DECAY=0.05 --set FOOD_PATCHES=8
uv run python scripts/hormone_assay.py --dir results/hormone_state/patch8/meal_on
uv run python scripts/hormone_analyze.py --dir results/hormone_state/patch8/chronic_meal --cond off=results/hormone/patch8/off --cond on=results/hormone_state/patch8/meal_on
```

호르몬 없이 진화한 유전체의 기준선은 `hormone_assay.py`에 `--src 2 --decay 0.05 --out <파일>`을 준다.

## 수렴 분석

```bash
uv run python -m scripts.embodied_multiseed_analyze --dir results/embodied_run
```

## 뷰어

```bash
uv run python -m http.server 8765 --directory viewer
```

뷰어는 별도 JavaScript 구현이다. Python 엔진과 의미론이 다를 수 있다([연산 스택 ADR](adr/compute-stack.md)).

뷰어는 기본 세계만 구현한다. 기능 스위치([src/features.py](../src/features.py))의 기본이 아닌 변형은 뷰어에 없다.
