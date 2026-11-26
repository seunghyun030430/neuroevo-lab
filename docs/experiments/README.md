# 이전 실험 기록

단일 개체 에피소드 · 직접 가중치 유전 · CMA-ES 컨셉으로 진행한 이전 실험 기록이다. 새 프로젝트 방향은 [docs/vision.md](../vision.md)에 정의하며, 기존 코드(`pneuro/`)와 이 기록은 참고용으로 보존한다.

- 이전 실험 상세 설계: [legacy-design.md](legacy-design.md)
- 수치 원본: 각 버전의 `results/eval.json`과 `results/report.md`

## 작성 규칙

- 새 실험 버전을 확정하면 `vN.md`를 추가하고 아래 목록 표에 한 줄 더한다.
- 절은 **가설 · 변경점 · 결과 · 적대적 검토 · 다음 액션**으로 구성한다.
- 통계 해석은 [.claude/rules/common.md](../../.claude/rules/common.md)의 과학적 해석 규칙을 따른다.

```markdown
# vN. 제목

- 상태: 진행 중 | 완료 | 폐기
- 날짜: YYYY-MM-DD
- 산출물: [report.md](../../results/report.md)

## 가설

## 변경점

## 결과

## 적대적 검토

## 다음 액션
```

## 목록

| 버전 | 요약 | 상태 | 산출물 |
| --- | --- | --- | --- |
| [v1](v1.md) | 초기 생태계 · 5종 코어 비교 (독성/가치표 신호 부족) | 완료 | [archives/v1/results/report.md](../../archives/v1/results/report.md) |
| [v2](v2.md) | 미각 · 능동 섭취 · 커리큘럼 · `mlp_hebb` 도입 (생애 중 학습 실패) | 완료 | [archives/v2/results/report.md](../../archives/v2/results/report.md) · [v2-review.md](v2-review.md) |
| [v3](v3.md) | 매 생애 가치 재배정 · `mlp_small` · lesion · 5 seed (학습 미발현, 대조군 역전) | 완료 | [results/report.md](../../results/report.md) |
