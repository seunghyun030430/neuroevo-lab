---
name: experiment-review
description: results/eval.json과 소스코드를 대조해 실험 결과에 대한 적대적 검토(표본 수, s.e. 겹침, 기준선 편향, lesion 효과, 문서 드리프트)를 작성한다.
argument-hint: "[eval.json 경로. 기본 results/eval.json]"
disable-model-invocation: true
---

# 실험 적대적 검토

입력은 `$ARGUMENTS`다. 비어 있으면 `results/eval.json`을 대상으로 한다.

목표는 과장과 숨은 편향을 걸러내는 것이다. 수치 하나로 승패를 단정하지 않고, 원자료(`eval.json`)와 코드로 인과를 검증한다.

## 흐름

| 단계 | 할 일 |
| --- | --- |
| 1. 원자료 확인 | `eval.json`의 provenance · seed 수 · 시나리오 · 아키텍처 목록 확인 |
| 2. 통계 검정 | seed별 분포 확인, 평균 ± s.e. 겹침 여부 및 쌍체 차이 점검 |
| 3. 편향 · 대조군 감사 | 무기억 기준선(`mlp`, `mlp_small`) 편향, 생존 편향, `pyr_add` ablation, `alpha=0` lesion 확인 |
| 4. 드리프트 점검 | `README.md` · `docs/experiments/`와 실제 코드/결과 불일치 탐색 |
| 5. 보고 | 아래 형식으로 출력. 파일 저장은 사용자가 요청할 때만 |

## 지키는 것

- **읽기 전용이 기본이다.** 보고서 파일 작성이나 코드 수정은 사용자 확인 후에 한다.
- **표본과 오차 없이 결론을 쓰지 않는다.** 오차가 겹치면 "지지 실패 / 차이 미확인"으로 판정한다.
- **무기억 대조군을 먼저 본다.** `mlp` 또는 `mlp_small`에서도 양수 `learning_gain`이 나오면 지표 편향으로 분류한다.
- **평균 식사 횟수를 반드시 확인한다.** 생애당 식사 횟수가 적으면 학습 실패와 측정 불가(표본 부족)를 분리해 적는다.

## 출력 형식

```markdown
## 0. 판정 요약
- 핵심 가설: 지지 | 지지 실패 | 반증 | 측정 불가
- 주요 결함 1~3줄

## 1. 원자료 · 프로비넌스
- commit, constants 해시, seed 수, 평가 월드 수

## 2. 통계 · 대조군 점검
- 2×2 결과, 크기 대조군(`mlp_small`), ablation(`pyr_add`), lesion(`alpha=0`)

## 3. 편향 · 한계 (적대적 비판)
- 무기억 기준선 편향, 생존 편향, 표본 부족 등

## 4. 다음 실험 전 선행 조건
- 우선순위 순 1~3개
```
