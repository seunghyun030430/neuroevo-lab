# Neuroevo Lab

생물학적 적응 지능과 생명다움이 어떤 최소 조건에서 창발하는지 탐구하는 가상 생태계 실험 플랫폼.
압축된 발달 레시피 · 신체 · 센서 · 뇌 공진화 · 생애 내 국소 가소성 · 다중 개체 내생적 자연선택의 네 축을 추상화해 시뮬레이션한다.
자세한 문제의식과 로드맵은 [docs/vision.md](docs/vision.md).

> 단일 개체 CMA-ES 실험(`pneuro/`), v3 다중 개체 오라클 생태계, 손상 누적 노화 모드는 정리했다. 코드와 산출물은 git 태그 [`archive/pre-diet`](https://github.com/seunghyun030430/neuroevo-lab/tree/archive/pre-diet)에 남아 있다.

```
.claude/            작업 규칙 · 세션 훅
.github/workflows   pytest CI
docs/               비전 · ADR · 명령
experiments/        실험 구성 파일(조건 × seed)
scripts/            다중 seed 실행 · 실험 실행기 · 분석
src/genome.py       15파라미터 발생 유전체 · 식성 형질, 발생(유전체 → 세포 몸)
src/embodied.py     체화 2D 생태계(Numba 틱 커널)
src/features.py     기능 스위치(먹이 · 감각 · 접촉 · 포식 · 식성 · 호르몬 · 세포 상한)
tests/              발달 · 생태계 불변식 · 실험 도구 테스트
viewer/             단일 파일 인터랙티브 뷰어
```

## 빠른 시작

```bash
uv sync
uv run pytest -q
uv run python scripts/embodied_multiseed.py --seed 0 --ticks 40000 --out results/embodied_run
uv run python -m http.server 8765 --directory viewer
```

개별 명령과 옵션은 [docs/commands.md](docs/commands.md).

## 규칙

| 파일 | 적용 |
| --- | --- |
| [common.md](.claude/rules/common.md) | 항상 |
| [docs.md](.claude/rules/docs.md) | 모든 `.md` |

## 문서

| 문서 | 내용 |
| --- | --- |
| [docs/vision.md](docs/vision.md) | 프로젝트 목적 · 핵심 가설(4대 축) · 최소 조건 탐색 · 빌드업 방향 |
| [docs/adr/README.md](docs/adr/README.md) | 주제별 설계 결정 기록(ADR) 및 선행연구 근거 |
| [docs/commands.md](docs/commands.md) | 설치 · 실행 · 분석 명령 |
