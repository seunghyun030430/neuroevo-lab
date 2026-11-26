# Neuroevo Lab

생물학적 적응 지능과 생명다움이 어떤 최소 조건에서 창발하는지 탐구하는 가상 생태계 실험 플랫폼.
압축된 발달 레시피 · 신체 · 센서 · 뇌 공진화 · 생애 내 국소 가소성 · 다중 개체 내생적 자연선택의 네 축을 추상화해 시뮬레이션한다.
자세한 문제의식과 로드맵은 [docs/vision.md](docs/vision.md).

> 기존 단일 개체 · CMA-ES 기반 실험 코드(`pneuro/`, `tests/`, `scripts/`)와 산출물(`runs/`, `results/`, `archives/`)은 참고용으로 보존한다.

```
.claude/hooks       세션 시작 환경 · 캐시 점검 훅
.claude/rules       작업 규칙. 아래 규칙 표
.claude/skills      반복 절차 스킬
.github/workflows   pytest CI
archives/           이전 실험 산출물
docs/               비전 · 명령 · 이전 실험 기록
pneuro/             참고용 이전 시뮬레이터 · 모델 · 진화 · 평가 · 리포트 · 뷰어
results/            이전 평가 결과(eval.json · report.md · PNG)
runs/               이전 진화 챔피언 · 학습 이력
scripts/            참고용 이전 파이프라인 실행 스크립트
src/                새 다중 개체 생태계 · 발달 · 진화 코어
tests/              코어 · 파이프라인 · 지표 불변식 테스트
viewer/             단일 파일 인터랙티브 뷰어(index.html, 생성물 · git 미추적)
```

## 빠른 시작

```bash
uv sync
uv run pytest -q
scripts/run_all.sh 1000 5
uv run python -m http.server 8765 --directory viewer
```

개별 명령과 옵션은 [docs/commands.md](docs/commands.md).

## 규칙

| 파일 | 적용 |
| --- | --- |
| [common.md](.claude/rules/common.md) | 항상 |
| [sim-and-models.md](.claude/rules/sim-and-models.md) | `pneuro/constants.py` · `sim.py` · `models.py` · `worlds.py` |
| [docs.md](.claude/rules/docs.md) | 모든 `.md` |

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/vision.md](docs/vision.md) | 프로젝트 목적 · 핵심 가설(4대 축) · 최소 조건 탐색 · 빌드업 방향 |
| [docs/adr/README.md](docs/adr/README.md) | 주제별 설계 결정 기록(ADR) 및 선행연구 근거 |
| [docs/experiments/README.md](docs/experiments/README.md) | 이전 실험 컨셉 설계 · 기록 · 적대적 검토 |
| [docs/commands.md](docs/commands.md) | 설치 · 실행 · 캐시 초기화 명령 |
| [results/report.md](results/report.md) | 참고용 이전 자동 생성 평가 리포트 |
