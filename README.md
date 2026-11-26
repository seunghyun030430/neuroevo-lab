# Neuroevo Lab

생물학적 뉴런 모델(수상돌기 구획, 국소 헤브 가소성 등)과 점 뉴런(MLP · GRU)의
생애 중 적응 · OOD 일반화 · 파라미터 효율을 절차적 생태계에서 CMA-ES 신경진화로 비교하는 실험 플랫폼.
환경 · 진화 · 평가 · 뷰어는 뉴런 코어와 독립적이다.

```
.claude/hooks       세션 시작 환경 · 캐시 점검 훅
.claude/rules       작업 규칙. 아래 규칙 표
.claude/skills      반복 절차 스킬
.github/workflows   pytest CI
archive_v1 · v2     이전 버전 실험 산출물
docs/               설계 · 명령 · 실험 기록. 아래 문서 표
pneuro/             시뮬레이터 · 모델 · 진화 · 평가 · 리포트 · 뷰어
results/            최신 평가 결과(eval.json · report.md · PNG)
runs/               진화 챔피언 · 학습 이력
scripts/            전체 파이프라인 실행 스크립트
tests/              코어 · 파이프라인 · 지표 불변식 테스트
viewer/             단일 파일 인터랙티브 뷰어(index.html)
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
| [docs/design.md](docs/design.md) | 환경 · 감각 · 신경 코어 · 2×2 설계 · OOD 시나리오 · 뷰어 |
| [docs/commands.md](docs/commands.md) | 설치 · 개별 실행 · 캐시 초기화 · 스킬 호출 명령 |
| [docs/experiments](docs/experiments/README.md) | 실험 버전별 가설 · 변경점 · 결과 · 적대적 검토(v1–v3) |
| [docs/REVIEW_v2.md](docs/REVIEW_v2.md) | v2 외부 비교 리뷰 적대적 검증 |
| [results/report.md](results/report.md) | 현재 버전(v3) 자동 생성 평가 리포트 |
