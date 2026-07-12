# Gold Label

`gold_label_final.csv`는 Retriever 성능 평가에 사용하는 최종 정답 데이터입니다.

- `relevance = 2`: 직접적인 정답 근거
- `relevance = 1`: 부분적으로 관련된 보조 근거
- `relevance = 0`: 무관한 문서

최종 모델 비교에서는 기본적으로 `relevance >= 2`를 정답 기준으로 사용합니다.

Gold Label은 BM25 및 Dense Retriever에서 수집한 후보 문서를 통합한 뒤,
사람이 직접 관련도를 검토하는 Pooling 방식으로 구축했습니다.
