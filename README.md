# RAG RetrieverBench

**Retrieval Benchmark · Gold Label · Quantitative Evaluation**

동일한 Gold Label과 평가 조건을 기반으로 BM25, Dense Retrieval,
Hybrid Search 및 Reranking의 검색 성능을 정량적으로 비교하고
질의별 실패 원인을 분석하는 Retrieval Benchmark 프로젝트입니다.

![nDCG@10 comparison](assets/ndcg_at_10.png)

## 핵심 결과
![Retrieval Performance Comparison](assets/retrieval-performance-comparison.png)

> nDCG@10 기준 검색 파이프라인 8개 비교 · Relevance ≥ 2 · 평가 질의 30개

| 항목 | 결과 |
|---|---:|
| 평가 문서 | 개인정보·보안 공개 PDF 6종 |
| 청크 | 1,833개 |
| 평가 질의 | 30개 |
| 직접 근거 질의–청크 쌍 | 61개(고유 청크 17개) |
| 비교 파이프라인 | 8개 |
| 최종 Hit@10 | **1.0000** |
| 최종 Recall@10 | **0.9333** |
| 최종 MRR@10 | **0.9400** |
| 최종 nDCG@10 | **0.8757** |
| BM25 대비 nDCG@10 | **약 32.0% 개선** |

최종 평가는 직접 근거(Relevance ≥ 2)를 관련으로 집계했습니다. `08_full_pipeline`의 최종 구성은 다음과 같습니다.

```text
BM25 + BGE-M3 + Jina-v3
            ↓
          RRF
            ↓
BAAI/bge-reranker-v2-m3
```

## 프로젝트 목적

RAG를 구현하는 데서 끝내지 않고, **어떤 검색 구조가 실제로 더 높은 검색 품질을 만드는지 검증**하는 것을 목표로 했습니다.

- 동일한 Gold Label과 평가 조건 적용
- Sparse·Dense·Hybrid·Re-ranker 단계별 비교
- Hit@K, Recall@K, Precision@K, MRR@K, nDCG@K 자동 계산
- 평균 점수뿐 아니라 질의별 성공·실패 사례 분석
- 정량 지표를 근거로 최종 검색 파이프라인 선정

## 비교 모델

- BM25
- BAAI/bge-m3
- jinaai/jina-embeddings-v3
- RRF Hybrid: BM25+BGE, BM25+Jina, BM25+BGE+Jina
- BAAI/bge-reranker-v2-m3
- dragonkue/bge-reranker-v2-m3-ko

## 저장소 구조

```text
rag-retrieval-evaluation/
├── notebooks/                  # 01~08 실험 및 전체 자동 실행
├── data/                       # 공개용 청크 샘플과 문서 통계
├── gold/                       # Gold Label 및 후보 풀
├── results/
│   ├── metrics/                # 단계별 모델 성능
│   ├── cases/                  # 개선·저하·실패 사례
│   ├── evaluation/             # 검색 결과 단위 평가 파일
│   └── service_pipeline_sample/# 08 전체 파이프라인 실행 결과
├── docs/                       # 구조와 상세 분석
├── corpus/                     # 원문 공개 제한 안내
└── requirements.txt
```

## Notebook Workflow

1. `01_extract_and_chunk.ipynb` — PDF 추출 및 청킹
2. `02_bm25_baseline.ipynb` — BM25 검색
3. `03_evaluate_bm25.ipynb` — BM25 평가
4. `04_dense_retriever.ipynb` — BGE-M3·Jina-v3 비교
5. `05_final_result_analysis.ipynb` — BM25·Dense 통합 분석
6. `06_hybrid_search.ipynb` — RRF Hybrid Search
7. `07_reranker.ipynb` — Re-ranker 적용 및 분석
8. `08_full_pipeline.ipynb` — Gold Label 입력부터 최종 모델 선정까지 자동 실행

## 빠른 확인

코드를 실행하지 않고 결과만 확인하려면 다음 파일을 보면 됩니다.

- 최종 비교: [`results/service_pipeline_sample/final_k10_model_comparison.csv`](results/service_pipeline_sample/final_k10_model_comparison.csv)
- 최종 모델: [`results/service_pipeline_sample/best_overall_model.csv`](results/service_pipeline_sample/best_overall_model.csv)
- 개선 사례: [`results/cases/improved_queries.csv`](results/cases/improved_queries.csv)
- 저하 사례: [`results/cases/degraded_queries.csv`](results/cases/degraded_queries.csv)
- 대표 사례: [`results/cases/representative_cases.csv`](results/cases/representative_cases.csv)

## 실행 방법

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

원본 PDF는 저작권과 저장소 용량 문제로 포함하지 않았습니다. `corpus/README.md`의 안내에 따라 문서를 준비한 뒤 노트북을 순서대로 실행할 수 있습니다. 빠르게 구조를 확인하려면 공개 샘플 데이터와 결과 CSV를 활용할 수 있습니다.

## 결과 해석 시 주의

- 평가 질의는 30개로, 대규모 일반화 성능을 보장하지 않습니다.
- Gold Label은 사람이 직접 검토했지만 단일 평가자 기준입니다.
- `01~07` 단계별 실험은 BM25+Jina RRF 후보에 BGE Reranker를 적용해 nDCG@10 0.8745를 기록했습니다. `08_full_pipeline`의 최종 평가는 BM25·Jina-v3·BGE-M3 3-way RRF 후보를 같은 Reranker로 재정렬해 0.8757을 기록했습니다.
- 본 README의 최종 수치는 `08_full_pipeline` 실행 결과를 기준으로 합니다.

상세 분석은 [`docs/benchmark_report.md`](docs/benchmark_report.md)에서 확인할 수 있습니다.
