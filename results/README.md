# Results Guide

## Canonical result

이 저장소의 대표 성과 수치는 `08_full_pipeline.ipynb`의 재실행 결과를 기준으로 합니다.

- `service_pipeline_sample/final_k10_model_comparison.csv`: 8개 파이프라인 최종 비교
- `service_pipeline_sample/best_overall_model.csv`: 최종 선정 모델
- `service_pipeline_sample/final_summary.json`: 실행 설정과 요약

## Why numbers differ slightly

`metrics/final_model_comparison.csv`는 01~07 단계별 실험에서 생성한 결과이고,
`service_pipeline_sample/final_k10_model_comparison.csv`는 08 전체 자동 실행 파이프라인의 결과입니다.
후보 풀과 실행 흐름 차이로 일부 수치가 소수점 수준에서 다를 수 있습니다.
README와 이력서의 대표 수치는 08 전체 파이프라인 결과를 사용합니다.
