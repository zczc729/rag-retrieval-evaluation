# RAG Retrieval Evaluation Lab
### Gold-Label Benchmark for Retriever and Re-ranker Evaluation

> 개인정보 보호 및 소프트웨어 보안 문서를 기반으로 BM25, Dense Retrieval, Hybrid Search, Re-ranker의 검색 성능을 동일한 Gold Label 기준에서 비교하는 Retrieval 평가 프로젝트입니다.  
> 문서와 Gold Label을 입력하면 전체 검색 모델을 실행하고, 정량 평가부터 최종 모델 선정과 실패 사례 분석까지 자동으로 수행합니다.

---

## Overview

RAG 시스템은 검색된 문서를 근거로 답변을 생성합니다. 따라서 Retriever가 정답 근거를 찾지 못하면 LLM의 성능이 높더라도 정확한 답변을 생성하기 어렵습니다.

하지만 일반적인 RAG 프로젝트에서는 최종 답변만 확인하는 경우가 많아 다음 문제를 구분하기 어렵습니다.

- Retriever가 정답 근거를 찾지 못한 검색 실패
- 정답 근거는 검색했지만 순위가 낮은 Ranking 실패
- 적절한 근거를 검색했지만 LLM이 잘못 답한 생성 실패
- 여러 정답 근거 중 일부만 검색한 부분 실패

이 프로젝트에서는 LLM 답변 생성을 평가 범위에서 제외하고, **Retriever와 Re-ranker가 정답 근거 Chunk를 얼마나 정확하게 검색하고 상위에 배치하는지**를 독립적으로 평가했습니다.

BM25, BGE-M3, Jina-v3, RRF Hybrid Search, BGE 계열 Re-ranker를 동일한 데이터와 Gold Label로 비교하고, 다음 지표를 자동으로 계산했습니다.

- Hit@K
- Recall@K
- Precision@K
- MRR@K
- nDCG@K

최종적으로 `gold_label.csv`와 `chunks.csv`를 입력하면 검색, 평가, 모델 선정, 사례 분석을 한 번에 실행할 수 있는 함수형 Benchmark Pipeline을 구현했습니다.

---

## Table of Contents

- [Project Goals](#project-goals)
- [Background](#background)
- [Evaluation Scope](#evaluation-scope)
- [Dataset](#dataset)
- [Gold Label Construction](#gold-label-construction)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Retrieval Models](#retrieval-models)
- [Hybrid Search](#hybrid-search)
- [Re-ranker](#re-ranker)
- [Evaluation Metrics](#evaluation-metrics)
- [Evaluation Settings](#evaluation-settings)
- [Evaluation Results](#evaluation-results)
- [Final Model](#final-model)
- [Model Analysis](#model-analysis)
- [Query-level Analysis](#query-level-analysis)
- [Case Study](#case-study)
- [Failure Analysis](#failure-analysis)
- [Automated Benchmark Pipeline](#automated-benchmark-pipeline)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [How to Run](#how-to-run)
- [Retrospective](#retrospective)
- [Note](#note)

---

## Project Goals

이 프로젝트의 목표는 특정 Retriever가 항상 가장 우수하다고 주장하는 것이 아니라, **주어진 문서와 평가 질문에서 어떤 검색 방식이 효과적인지를 객관적인 수치로 확인하는 것**입니다.

주요 목표는 다음과 같습니다.

- 개인정보 보호 및 보안 PDF를 동일한 기준으로 전처리하고 Chunk 데이터 구성
- 질문별 정답 근거를 정의한 Gold Label 평가셋 구축
- BM25 기반 Sparse Retrieval 구현
- BGE-M3와 Jina-v3 기반 Dense Retrieval 구현
- RRF 기반 2-way 및 3-way Hybrid Search 구현
- BGE 계열 Cross-Encoder Re-ranker 적용
- 검색 모델별 정량 성능 비교
- Top-10과 relevance 2 기준 최고 모델 자동 선정
- 질문별 최적 모델과 공통 실패 사례 분석
- 새로운 Gold Label에도 재사용할 수 있는 자동 평가 Pipeline 구축

---

## Background

이전 법령 RAG 프로젝트에서는 Dense Search와 BM25를 결합한 Hybrid Search를 구현하고, Re-ranker를 적용해 검색 품질을 개선했습니다.

그러나 당시 평가는 소수 질문에 대한 정성 분석 중심이었기 때문에 다음 한계가 있었습니다.

### 1. 모델 간 객관적인 비교 부족

특정 질문에서 검색 결과가 좋아졌는지는 확인할 수 있었지만, 전체 질문을 기준으로 어느 모델이 더 우수한지 수치로 판단하기 어려웠습니다.

### 2. 검색 실패와 생성 실패의 혼재

최종 답변이 잘못되었을 때 원인이 검색 결과인지 LLM 생성인지 명확히 구분하기 어려웠습니다.

### 3. 정답 근거의 기준 부재

검색 결과가 질문과 관련 있어 보이더라도 실제로 답변에 사용할 수 있는 직접 근거인지 일관된 기준으로 판단하기 어려웠습니다.

### 4. 성공 사례 중심 평가

대표 성공 사례만으로는 모델의 안정성을 설명하기 어려웠고, 전체 질문에서 반복되는 실패 유형을 파악할 수 없었습니다.

이를 해결하기 위해 이번 프로젝트에서는 **Retrieval 단계만 분리해 평가하는 Benchmark 환경**을 구축했습니다.

---

## Evaluation Scope

### 포함 범위

- PDF 텍스트 추출
- Chunking 및 Metadata 구성
- 평가 질문 작성
- Gold Label 구축
- BM25 Retrieval
- Dense Retrieval
- RRF Hybrid Search
- Cross-Encoder Re-ranking
- 정량 지표 계산
- 최고 모델 자동 선정
- 성공·부분 실패·실패 사례 추출
- 쿼리별 모델 비교

### 제외 범위

- LLM 답변 생성
- Answer Correctness
- Faithfulness
- Hallucination 평가
- LLM Judge
- Prompt 비교

LLM 생성을 제외함으로써 Retriever와 Re-ranker 자체의 검색 품질을 독립적으로 평가했습니다.

---

## Dataset

평가 Corpus는 개인정보 보호 및 소프트웨어 보안 분야의 공개 PDF 6개로 구성했습니다.

### 개인정보 보호 분야

- 개인정보 보호법 표준 해석례
- 개인정보 법령해석 사례 30선
- 개인정보 처리방침 작성지침
- 개인정보의 기술적·관리적 보호조치 기준 해설서

### 소프트웨어 보안 분야

- 소프트웨어 보안약점 진단가이드
- Python 시큐어코딩 가이드

### Dataset Summary

| 항목 | 수량 |
|---|---:|
| PDF 문서 | 6개 |
| 전체 Chunk | 1,833개 |
| 평가 질문 | 30개 |
| 질문 주제 | 10개 |
| 주제별 표현 변형 | 3개 |
| 직접 정답 Chunk | 61개 |
| 최종 평가 기준 | relevance = 2 |

각 주제는 표현과 난이도를 달리한 3개의 질문으로 구성했습니다.

예를 들어 동일한 주제라도 다음처럼 질문 형태를 변형했습니다.

```text
공동현관 출입번호는 개인정보에 해당하나요?
아파트 현관 비밀번호도 개인정보로 볼 수 있나요?
배송업체가 공동현관 비밀번호를 저장해도 되나요?
```

이를 통해 단순 키워드 일치뿐 아니라 사용자 표현 변화에 대한 검색 안정성도 확인했습니다.

---

## Gold Label Construction

Retriever를 평가하려면 각 질문에 대해 어떤 Chunk가 직접적인 정답 근거인지 정의해야 합니다.

이 프로젝트에서는 특정 모델에 유리한 평가셋이 만들어지는 것을 줄이기 위해 여러 Retriever의 결과를 Pooling한 뒤 직접 검토했습니다.

### Construction Process

```text
평가 질문 작성
        ↓
BM25 Top-N 후보 검색
        ↓
BGE-M3 Top-N 후보 검색
        ↓
Jina-v3 Top-N 후보 검색
        ↓
후보 결과 통합 및 중복 제거
        ↓
질문과 Chunk 직접 검토
        ↓
Relevance Label 부여
        ↓
gold_label_final.csv 생성
```

### Relevance Criteria

| Relevance | 기준 |
|---:|---|
| 0 | 질문과 관련 없음 |
| 1 | 주제와 일부 관련 있으나 직접적인 답변 근거로 부족 |
| 2 | 질문에 직접 답할 수 있는 핵심 근거 |

최종 평가에서는 `relevance = 2`인 Chunk만 정답으로 사용했습니다.

### Why Pooling?

BM25 결과만으로 Gold Label을 만들면 키워드 검색에 유리한 Chunk만 평가 대상에 포함될 수 있습니다.

Dense 모델 하나만 사용해도 해당 임베딩 모델이 검색한 후보에 평가셋이 편향될 수 있습니다.

따라서 다음 세 검색 결과를 함께 사용했습니다.

```text
BM25
BGE-M3
Jina-v3
```

복수 Retriever의 후보를 통합함으로써 Gold Label 후보의 다양성을 확보했습니다.

---

## Tech Stack

| Category | Stack |
|---|---|
| Language | Python |
| Environment | Jupyter Notebook |
| PDF Processing | PyMuPDF |
| Data Processing | Pandas, NumPy |
| Sparse Retrieval | BM25Okapi |
| Dense Model | BAAI/bge-m3 |
| Dense Model | jinaai/jina-embeddings-v3 |
| Hybrid Search | Reciprocal Rank Fusion |
| Re-ranker | BAAI/bge-reranker-v2-m3 |
| Re-ranker | dragonkue/bge-reranker-v2-m3-ko |
| Evaluation | Hit@K, Recall@K, Precision@K, MRR@K, nDCG@K |
| Visualization | Matplotlib |
| Device | Apple Silicon MPS |
| Output | CSV, JSON, Notebook Report |

---

## Project Structure

```text
RAG Retrieval Evaluation Lab/
├── corpus/
│   ├── privacy/
│   └── security/
│
├── data/
│   ├── chunks.csv
│   └── pdf_stats.csv
│
├── gold/
│   ├── gold_label_final.csv
│   └── pooled_gold_candidates.csv
│
├── notebooks/
│   ├── 01_extract_and_chunk.ipynb
│   ├── 02_bm25_baseline.ipynb
│   ├── 03_evaluate_bm25.ipynb
│   ├── 04_dense_retriever.ipynb
│   ├── 05_final_result_analysis.ipynb
│   ├── 06_hybrid_search.ipynb
│   ├── 07_re_ranker.ipynb
│   └── 08_gold_label_full_benchmark_functional.ipynb
│
├── eval_result/
│   ├── eval_results/
│   ├── failed_cases/
│   ├── metrics/
│   ├── runs/
│   └── service_pipeline/
│
├── archive_old/
│   ├── old_eval_result/
│   └── old_outputs/
│
├── README.md
└── requirements.txt
```

### Main Files

| 파일 | 설명 |
|---|---|
| `chunks.csv` | 검색 대상 전체 Chunk와 Metadata |
| `pdf_stats.csv` | PDF별 페이지 및 Chunk 통계 |
| `gold_label_final.csv` | 질문별 직접 정답 Chunk |
| `pooled_gold_candidates.csv` | Gold Label 검토용 통합 후보 |
| `runs/` | 모델별 Raw 검색 결과 |
| `eval_results/` | 쿼리별 평가 결과 |
| `metrics/` | 모델별 K 기준 종합 지표 |
| `failed_cases/` | 실패 및 부분 실패 사례 |
| `service_pipeline/` | 전체 자동 실행 결과 |

대용량 원본 PDF, 모델 Cache, Embedding Cache 등은 저장소 용량을 고려해 제외하거나 샘플 형태로 제공합니다.

---

## Pipeline

전체 파이프라인은 다음과 같습니다.

```text
PDF Documents
      ↓
Text Extraction
      ↓
Fixed-size Chunking
      ↓
chunks.csv
      ↓
Gold Label Questions
      ↓
BM25 / BGE-M3 / Jina-v3 Retrieval
      ↓
RRF Hybrid Search
      ↓
Cross-Encoder Re-ranking
      ↓
Gold Label Matching
      ↓
Metric Calculation
      ↓
Best Model Selection
      ↓
Success / Partial Failure / Failure Analysis
```

### Benchmark Execution Flow

```text
gold_label_final.csv
chunks.csv
        ↓
Input Validation
        ↓
BM25 Index Build
        ↓
Dense Embedding Load or Build
        ↓
Individual Retriever Execution
        ↓
Hybrid Combination
        ↓
Re-ranking
        ↓
Top-K Evaluation
        ↓
Model Comparison
        ↓
Final Report Generation
```

---

## Retrieval Models

## 1. BM25

BM25는 질문과 Chunk 사이의 단어 일치도를 기반으로 검색합니다.

전문 용어와 문서의 공식 표현이 질문에 직접 등장하는 경우 강점을 보였습니다.

### Strengths

- 별도의 모델 학습이나 임베딩 생성이 필요 없음
- 검색 속도가 빠름
- 고유 용어와 정확한 표현 검색에 강함
- 결과 해석이 비교적 쉬움

### Limitations

- 질문과 문서가 서로 다른 표현을 사용하면 검색이 어려움
- 의미적으로 유사하지만 단어가 다른 문서를 찾기 어려움
- 자연어로 길게 표현된 질문에서 핵심 단어의 영향이 약해질 수 있음

---

## 2. BGE-M3

`BAAI/bge-m3`를 사용해 질문과 Chunk를 벡터로 변환하고 의미적 유사도를 기준으로 검색했습니다.

### Strengths

- 사용자 표현과 문서 표현이 달라도 의미 기반 검색 가능
- 첫 번째 정답을 빠르게 상위에 배치
- 이번 평가에서 가장 높은 MRR@10 기록

### Limitations

- 여러 개의 정답 근거를 모두 검색하는 Recall에서는 최종 Re-ranker보다 낮음
- 의미적으로 비슷하지만 직접 답변 근거가 아닌 Chunk가 상위에 포함될 수 있음

---

## 3. Jina-v3

`jinaai/jina-embeddings-v3`를 두 번째 Dense Retriever로 사용했습니다.

BGE-M3와 비교해 모델별 임베딩 특성과 질문 표현 변화에 따른 차이를 분석했습니다.

### Strengths

- 자연어 기반 질문에 안정적인 의미 검색
- 일부 질문에서 BGE-M3가 놓친 정답 후보 검색
- BM25와 결합했을 때 후보 다양성 보완

### Limitations

- 평균 MRR과 nDCG에서는 BGE-M3보다 낮은 결과
- 의미적으로 유사한 일반 설명 Chunk가 상위에 배치되는 사례 존재

---

## Hybrid Search

BM25와 Dense Retriever의 결과를 결합하기 위해 RRF, Reciprocal Rank Fusion을 적용했습니다.

### RRF Score

```text
RRF(d) = Σ 1 / (k + rank_i(d))
```

- `rank_i(d)`: 각 Retriever에서 문서 `d`의 순위
- `k`: 상위 순위에 점수가 과도하게 집중되는 것을 완화하는 상수

### Evaluated Combinations

```text
BM25 + BGE-M3
BM25 + Jina-v3
BM25 + BGE-M3 + Jina-v3
```

### Purpose

| 목적 | 설명 |
|---|---|
| 후보 다양성 확보 | 서로 다른 Retriever가 찾은 문서를 통합 |
| Keyword 보완 | Dense가 놓친 정확한 표현을 BM25가 보완 |
| Semantic 보완 | BM25가 놓친 의미 기반 문서를 Dense가 보완 |
| Recall 향상 | 정답 Chunk가 후보에 포함될 가능성 확대 |
| Re-ranker 입력 개선 | 더 다양한 후보를 정밀 재정렬 단계에 전달 |

### Observation

Hybrid Search가 단일 Dense 모델보다 항상 높은 성능을 기록하지는 않았습니다.

RRF는 각 Retriever의 실제 관련도 점수가 아니라 순위를 결합합니다. 따라서 여러 Retriever에서 중간 순위를 기록한 부분 관련 문서가 상위로 이동하거나, 단일 Dense 모델의 우수한 순위가 희석되는 경우가 있었습니다.

이 결과는 **Hybrid Search 적용 자체가 성능 향상을 보장하지 않으며, 조합과 후속 Re-ranking을 함께 평가해야 한다는 점**을 보여줍니다.

---

## Re-ranker

Hybrid Search로 확보한 후보 문서를 Cross-Encoder Re-ranker에 입력했습니다.

Retriever가 전체 Corpus에서 후보를 빠르게 찾는 역할을 한다면, Re-ranker는 질문과 각 후보 Chunk를 직접 비교해 최종 순서를 정밀하게 조정합니다.

### Evaluated Models

- `BAAI/bge-reranker-v2-m3`
- `dragonkue/bge-reranker-v2-m3-ko`

### Input

```text
Query + Candidate Chunk
```

### Process

```text
Hybrid Top-50 Candidates
        ↓
Query-Chunk Pair Scoring
        ↓
Re-ranker Score Calculation
        ↓
Descending Sort
        ↓
Final Top-10
```

### Role

- 정답 후보를 검색 결과 상단으로 이동
- 부분 관련 문서를 하위로 이동
- 첫 번째 정답 순위 개선
- 여러 정답 근거의 전체 순위 품질 개선

### Important Limitation

Re-ranker는 새로운 문서를 검색하지 않습니다.

정답 Chunk가 초기 Hybrid 후보에 포함되지 않으면 Re-ranker는 해당 실패를 복구할 수 없습니다.

```text
Retriever: 정답 후보를 찾는 역할
Re-ranker: 찾은 후보를 정확히 정렬하는 역할
```

---

## Evaluation Metrics

## Hit@K

Top-K 결과에 정답 Chunk가 하나 이상 존재하는지 평가합니다.

```text
Hit@K = 1, if at least one relevant Chunk is retrieved
Hit@K = 0, otherwise
```

모델이 질문별로 최소 하나의 정답 근거를 찾을 수 있는지 확인하는 지표입니다.

---

## Recall@K

전체 정답 Chunk 중 Top-K 안에 검색된 정답의 비율입니다.

```text
Recall@K =
Retrieved Relevant Chunks
÷
Total Relevant Chunks
```

하나의 질문에 여러 정답 근거가 있을 때 얼마나 빠짐없이 검색했는지를 평가합니다.

---

## Precision@K

Top-K 검색 결과 중 정답 Chunk가 차지하는 비율입니다.

```text
Precision@K =
Retrieved Relevant Chunks
÷
K
```

검색 결과에 무관한 Chunk가 얼마나 적은지 확인할 수 있습니다.

---

## MRR@K

첫 번째 정답 Chunk가 얼마나 높은 순위에 등장했는지 평가합니다.

```text
Reciprocal Rank = 1 / First Relevant Rank
MRR = Mean of Reciprocal Ranks
```

예시:

```text
정답 1위 → 1.0
정답 2위 → 0.5
정답 5위 → 0.2
```

---

## nDCG@K

관련 Chunk가 검색 결과 상단에 적절하게 배치되었는지를 평가합니다.

단순 정답 포함 여부뿐 아니라 전체 Ranking 품질을 반영합니다.

이 프로젝트에서는 최종 모델 선정의 주요 기준으로 `nDCG@10`을 사용했습니다.

---

## Evaluation Settings

```python
TOP_K = 10
RELEVANCE_THRESHOLD = 2
SELECT_METRIC = "nDCG@K"
```

### Selection Criteria

- 평가 범위: Top-10
- 직접 정답 기준: relevance 2 이상
- 최종 모델 선정 지표: nDCG@10

nDCG@10을 기준으로 사용한 이유는 정답 포함 여부와 함께 정답 근거의 전체 순위 품질을 반영할 수 있기 때문입니다.

다만 단일 지표에만 의존하지 않고 다음 지표를 함께 확인했습니다.

- Hit@10
- Recall@10
- Precision@10
- MRR@10
- nDCG@10
- 질문별 첫 정답 순위
- 질문별 정답 누락 수
- Re-ranking 전후 변화

---

## Evaluation Results

| Model | Hit@10 | Recall@10 | Precision@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.9333 | 0.7667 | 0.1567 | 0.7303 | 0.6634 |
| Dense BGE-M3 | 1.0000 | 0.8167 | 0.1667 | **0.9750** | 0.8199 |
| Dense Jina-v3 | 1.0000 | 0.8500 | 0.1733 | 0.9103 | 0.8065 |
| Hybrid BM25+BGE | 1.0000 | 0.8000 | 0.1633 | 0.8645 | 0.7566 |
| Hybrid BM25+Jina | 1.0000 | 0.8500 | 0.1733 | 0.8448 | 0.7809 |
| Hybrid BM25+Jina+BGE | 1.0000 | 0.8167 | 0.1667 | 0.9139 | 0.7957 |
| Korean BGE Re-ranker | 1.0000 | 0.9167 | 0.1867 | 0.8889 | 0.8657 |
| **BGE Re-ranker** | **1.0000** | **0.9333** | **0.1900** | 0.9400 | **0.8757** |

### Result Summary

- BM25는 정확한 키워드가 포함된 질문에서 강했지만 전체 Recall과 Ranking 품질이 가장 낮았습니다.
- BGE-M3는 `MRR@10 = 0.9750`으로 첫 정답을 가장 빠르게 상위에 배치했습니다.
- Jina-v3는 BGE-M3보다 높은 Recall을 기록했지만 MRR과 nDCG는 낮았습니다.
- Hybrid Search는 후보 다양성을 높였지만 단순 결합만으로는 Dense 모델을 항상 개선하지 못했습니다.
- Re-ranker 적용 후 Recall과 nDCG가 가장 크게 개선되었습니다.
- 최종 BGE Re-ranker는 전체 30개 질문에서 최소 하나 이상의 정답을 검색했습니다.

---

## Final Model

최종 모델은 다음 구조입니다.

```text
BM25 + BGE-M3 + Jina-v3
            ↓
    RRF Hybrid Search
            ↓
BAAI/bge-reranker-v2-m3
            ↓
       Final Top-10
```

### Final Performance

```text
Hit@10       : 1.0000
Recall@10    : 0.9333
Precision@10 : 0.1900
MRR@10       : 0.9400
nDCG@10      : 0.8757
```

### Improvement over BM25

| Metric | BM25 | Final Model | Difference |
|---|---:|---:|---:|
| Hit@10 | 0.9333 | 1.0000 | +0.0667 |
| Recall@10 | 0.7667 | 0.9333 | +0.1666 |
| Precision@10 | 0.1567 | 0.1900 | +0.0333 |
| MRR@10 | 0.7303 | 0.9400 | +0.2097 |
| nDCG@10 | 0.6634 | 0.8757 | +0.2123 |

BGE-M3가 MRR에서는 더 높은 점수를 기록했지만, 최종 모델은 여러 정답 근거를 더 많이 검색했고 전체 순위 품질을 나타내는 nDCG에서 가장 높은 성능을 보였습니다.

따라서 `nDCG@10`을 기준으로 최종 모델을 선정했습니다.

---

## Model Analysis

### BM25

BM25는 질문과 정답 Chunk에 동일한 핵심 용어가 포함된 경우 강한 성능을 보였습니다.

예를 들어 문서의 공식 용어를 직접 사용하는 질문에서는 Dense 모델보다 높은 순위를 기록하기도 했습니다.

반면 질문을 일상적인 표현으로 변경하거나 문서와 다른 용어를 사용할 경우 정답을 놓치는 사례가 발생했습니다.

---

### BGE-M3

BGE-M3는 첫 번째 정답을 빠르게 찾는 능력이 가장 뛰어났습니다.

`MRR@10 = 0.9750`으로 대부분의 질문에서 첫 번째 정답을 1위 또는 매우 높은 순위에 배치했습니다.

다만 하나의 질문에 정답 Chunk가 여러 개 있는 경우 일부 근거를 놓쳐 Recall에서는 Re-ranker보다 낮은 결과를 기록했습니다.

---

### Jina-v3

Jina-v3는 표현 변화가 있는 질문에서 의미적으로 관련된 후보를 안정적으로 검색했습니다.

BGE-M3보다 Recall은 높았지만, 첫 번째 정답의 순위와 전체 Ranking 품질에서는 BGE-M3보다 낮았습니다.

---

### Hybrid Search

Hybrid Search는 단일 Retriever에서 누락된 후보를 보완했지만, 모든 조합에서 성능이 개선되지는 않았습니다.

특히 단일 Dense 모델이 이미 정답을 높은 순위에 배치한 질문에서는 RRF 결합 과정에서 해당 순위가 낮아지는 경우가 있었습니다.

이는 Hybrid Search의 목적을 단순히 평균 점수 향상으로 보기보다, **후보 Recall을 높여 Re-ranker에 전달하는 단계**로 보는 것이 적절함을 보여줍니다.

---

### Re-ranker

Re-ranker는 Hybrid 후보 중 질문에 직접 답할 수 있는 Chunk를 상위로 이동시켰습니다.

그 결과 첫 정답의 순위뿐 아니라 다중 정답 검색과 전체 Ranking 품질이 개선되었습니다.

특히 BM25나 Dense에서 정답이 후보에는 있었지만 순위가 낮았던 질문에서 효과가 컸습니다.

---

## Query-level Analysis

전체 평균 성능은 BGE Re-ranker가 가장 높았지만, 질문별 최고 모델은 서로 달랐습니다.

| Model | Query-level Best Count |
|---|---:|
| Dense BGE-M3 | 11 |
| BM25 | 8 |
| BGE Re-ranker | 4 |
| Korean BGE Re-ranker | 4 |
| Hybrid BM25+Jina | 2 |
| Dense Jina-v3 | 1 |

### Interpretation

- BGE-M3는 많은 질문에서 첫 정답을 가장 빠르게 상위에 배치했습니다.
- BM25는 문서의 핵심 표현이 질문에 직접 포함된 경우 여전히 경쟁력 있는 결과를 보였습니다.
- Re-ranker는 개별 질문에서의 단독 승리 횟수보다 전체 Recall과 nDCG에서 안정적인 성능을 보였습니다.
- 하나의 Retriever가 모든 질문 유형에서 항상 우수하지는 않았습니다.

### Query Type Pattern

| 질문 유형 | 상대적으로 유리한 방식 |
|---|---|
| 정확한 전문 용어 포함 | BM25 |
| 일상 표현 및 의미 변형 | Dense Retrieval |
| 서로 다른 표현의 복합 질문 | Hybrid Search |
| 정답 후보는 있으나 순위가 낮음 | Re-ranker |
| 여러 근거가 필요한 질문 | 넓은 Candidate Retrieval + Re-ranking |

이 결과는 향후 질문 유형에 따라 Retriever를 선택하는 Query Router로 확장할 수 있음을 보여줍니다.

---

## Case Study

## Case 1. 성공 사례: 공동현관 출입번호

### Question

```text
공동현관 출입번호는 개인정보에 해당하나요?
```

### Result

최종 모델은 두 개의 정답 Chunk를 모두 Top-10 안에 검색했고, 첫 번째 정답을 1위에 배치했습니다.

```text
Recall@10 : 1.0
MRR@10    : 1.0
nDCG@10   : 1.0
```

### Analysis

공동현관 출입번호는 단독으로 특정 개인을 직접 식별하기 어려울 수 있지만, 주소나 세대 정보 등 다른 정보와 결합될 경우 개인정보로 판단될 수 있는 주제입니다.

최종 모델은 단순히 `비밀번호`라는 키워드가 포함된 보안 문서를 검색하는 데 그치지 않고, 공동주택 출입번호의 개인정보 판단과 관련된 직접 근거를 상위에 배치했습니다.

같은 주제를 다르게 표현한 질문에서도 안정적인 결과를 보였습니다.

```text
공동현관 출입번호
아파트 현관 비밀번호
배송업체의 공동현관 비밀번호 저장
```

이 사례는 사용자 표현이 달라져도 Dense Retrieval이 후보를 확보하고, Re-ranker가 직접 근거를 상위에 유지한 사례입니다.

---

## Case 2. 개선 사례: 코인 지갑 주소

### Question

```text
코인 지갑 주소만으로도 개인을 식별할 수 있나요?
```

### BM25 Result

```text
Retrieved Relevant Chunks : 1 / 2
First Relevant Rank       : 6
nDCG@10                   : 0.2184
```

### Final Model Result

```text
Retrieved Relevant Chunks : 2 / 2
First Relevant Rank       : 1
nDCG@10                   : 1.0000
```

### Analysis

문서에서는 `가상자산지갑 주소`와 같은 공식 표현이 사용되지만, 질문은 `코인 지갑 주소`라는 일상 표현을 사용했습니다.

BM25는 표현 불일치로 인해 정답 Chunk 하나만 낮은 순위에 배치했습니다.

Dense Retriever는 `코인 지갑`과 `가상자산지갑`의 의미적 연관성을 반영해 후보를 확보했고, Re-ranker가 직접 답변 근거를 1위로 이동시켰습니다.

### Improvement

```text
BM25 nDCG@10       : 0.2184
Final nDCG@10      : 1.0000
Difference         : +0.7816
```

이 사례는 사용자 표현과 문서 표현이 다른 질문에서 Dense Retrieval과 Re-ranking의 효과를 보여줍니다.

---

## Case 3. 개선 사례: 민원인 폭언 녹음

### Question

```text
관리사무소 직원이 민원인의 욕설을 증거로 녹음해도 개인정보 보호법 위반인가요?
```

### BM25 Result

```text
nDCG@10 : 0.2044
```

### Final Model Result

```text
First Relevant Rank : 1
Recall@10           : 1.0
nDCG@10             : 0.7904
```

### Analysis

질문에는 다음 조건이 동시에 포함되어 있습니다.

- 관리사무소 직원
- 민원인의 욕설
- 증거 확보 목적
- 음성 녹음
- 개인정보 보호법 위반 여부

BM25는 일부 핵심 단어를 포함한 문서를 찾았지만, 질문 전체의 상황을 직접 설명하는 Chunk의 순위가 낮았습니다.

최종 모델은 Hybrid 후보에서 질문의 전체 맥락과 가장 관련 있는 Chunk를 1위로 이동시켰고, 두 개의 정답 근거를 모두 검색했습니다.

### Improvement

```text
BM25 nDCG@10       : 0.2044
Final nDCG@10      : 0.7904
Difference         : +0.5860
```

이 사례는 단일 키워드보다 여러 조건의 관계가 중요한 질문에서 Re-ranker가 효과적이었음을 보여줍니다.

---

## Case 4. 부분 실패 사례: 개인정보 국외이전

### Question

```text
온라인 쇼핑몰이 고객 커뮤니티와 교육 운영을 위해 개인정보를 해외 서비스로 이전하려는 경우 처리방침에 공개하는 것만으로 충분한가요?
```

### Result

```text
Relevant Chunks     : 2
Retrieved Chunks    : 1
First Relevant Rank : 5
Recall@10           : 0.5
MRR@10              : 0.2
nDCG@10             : 0.2372
```

### Analysis

질문에는 여러 판단 요소가 포함되어 있습니다.

```text
온라인 쇼핑몰
고객 커뮤니티 운영
교육 서비스 운영
해외 서비스 이용
개인정보 국외이전
별도 동의 필요 여부
처리방침 공개의 충분성
```

최종 모델은 개인정보 국외이전과 관련된 근거 하나는 검색했지만, 처리방침 공개와 별도 동의 요건을 함께 판단하는 두 번째 근거는 놓쳤습니다.

이는 단일 Chunk만으로 답변하기 어려운 다중 근거 질문에서 발생한 부분 실패입니다.

### Cause

- 질문에 여러 조건과 법적 판단 요소가 동시에 포함됨
- 관련 내용이 서로 다른 Chunk에 분산되어 있음
- 의미적으로 유사한 일반적인 개인정보 처리방침 문서가 상위에 포함됨
- Top-10 안에서 필요한 두 번째 근거가 누락됨

### Improvement Direction

- Query Decomposition 적용
- 국외이전, 동의, 처리방침 공개를 하위 질문으로 분리
- Multi-query Retrieval 적용
- Parent-Child Retrieval 적용
- 다중 근거 질문에서 Candidate 수 확대

---

## Failure Analysis

최종 모델은 전체 30개 질문에서 최소 하나 이상의 정답을 검색해 Hit@10 1.0을 기록했습니다.

따라서 완전 실패보다는 **다중 정답 중 일부만 찾은 부분 실패**가 주요 한계로 확인되었습니다.

### Failure Type 1. 표현 불일치

```text
사용자 표현: 코인 지갑 주소
문서 표현: 가상자산지갑 주소
```

BM25는 표현 차이에 민감했으며 Dense Retrieval이 이를 보완했습니다.

### Failure Type 2. 다중 근거 누락

하나의 질문에 필요한 근거가 여러 Chunk에 나뉘어 있을 때 일부만 검색되는 문제가 있었습니다.

```text
국외이전 여부
별도 동의 요건
처리방침 공개
```

### Failure Type 3. 부분 관련 문서의 상위 배치

질문의 일부 키워드만 포함한 일반적인 설명 Chunk가 직접 정답보다 높은 순위에 배치되는 사례가 있었습니다.

### Failure Type 4. Hybrid Rank Dilution

단일 Dense 모델에서 정답이 높은 순위에 있었지만 RRF 결합 후 다른 모델의 부분 관련 후보가 추가되면서 순위가 낮아지는 사례가 있었습니다.

### Failure Type 5. Candidate Dependency

Re-ranker는 초기 후보에 포함되지 않은 정답을 복구하지 못했습니다.

따라서 Re-ranker 성능뿐 아니라 초기 Retriever의 Candidate Recall이 중요합니다.

---

## Automated Benchmark Pipeline

`08_gold_label_full_benchmark_functional.ipynb`에서는 전체 과정을 함수 단위로 구성했습니다.

마지막 실행 Cell에서 입력 경로와 설정값을 지정하면 전체 Benchmark가 실행됩니다.

### Input

```text
gold_label_final.csv
chunks.csv
```

### Main Execution

```python
result = run_full_benchmark(
    gold_label_path=GOLD_LABEL_PATH,
    chunks_path=CHUNKS_PATH,
    top_k=10,
    relevance_threshold=2
)
```

### Automated Tasks

```text
1. 입력 데이터 검증
2. 평가 질문 및 정답 Chunk 구성
3. BM25 검색 실행
4. BGE-M3 검색 실행
5. Jina-v3 검색 실행
6. Hybrid 조합 생성
7. Re-ranker 적용
8. 모델별 평가 지표 계산
9. 최종 모델 선정
10. 성공 사례 추출
11. 부분 실패 사례 추출
12. 쿼리별 최적 모델 분석
13. 결과 CSV 및 JSON 저장
```

### Generated Outputs

```text
service_pipeline/<run_timestamp>/
├── runs/
│   ├── bm25_run.csv
│   ├── dense_bge_m3_run.csv
│   ├── dense_jina_v3_run.csv
│   ├── hybrid_bm25_bge_run.csv
│   ├── hybrid_bm25_jina_run.csv
│   ├── hybrid_three_way_run.csv
│   └── reranker_run.csv
│
├── eval_results/
│   ├── bm25_eval_results.csv
│   ├── dense_bge_m3_eval_results.csv
│   ├── dense_jina_v3_eval_results.csv
│   ├── hybrid_eval_results.csv
│   └── reranker_eval_results.csv
│
├── metrics/
│   ├── final_k10_model_comparison.csv
│   ├── best_overall_model.csv
│   └── service_full_pipeline_metrics_clean.csv
│
├── cases/
│   ├── representative_cases_k10.csv
│   ├── best_model_success_cases_k10.csv
│   ├── best_model_failure_cases_k10.csv
│   ├── best_model_partial_cases_k10.csv
│   ├── query_winners_k10.csv
│   └── all_models_query_analysis.csv
│
└── summary/
    ├── final_summary.json
    └── final_summary.txt
```

### Reusability

기존 결과 CSV를 다시 읽어 비교하는 방식이 아니라, Gold Label에 포함된 질문을 기반으로 각 Retriever를 새로 실행합니다.

따라서 새로운 문서와 Gold Label을 준비하면 동일한 평가 기준으로 다른 Retrieval 환경도 비교할 수 있습니다.

---

## Limitations

| 한계 | 설명 |
|---|---|
| 제한된 평가 질문 | 10개 주제를 3개 표현으로 변형한 30개 질문으로 구성 |
| 제한된 도메인 | 개인정보 보호 및 소프트웨어 보안 문서 중심 |
| Gold Label 비용 | 새로운 Corpus마다 직접 정답 근거 검토 필요 |
| 고정 Chunking | Retrieval 전략 비교를 위해 Chunk Size와 Overlap을 고정 |
| Candidate 의존성 | 초기 후보에 없는 정답은 Re-ranker가 복구할 수 없음 |
| Latency 평가 부족 | 정확도 중심으로 평가하고 실행 시간과 메모리는 상세 비교하지 않음 |
| 다중 근거 질문 | 여러 Chunk를 함께 찾아야 하는 질문에서 일부 정답 누락 |
| 모델 규모 제한 | 로컬 Apple Silicon 환경에서 실행 가능한 모델 중심으로 비교 |

---

## Future Work

### 1. Query Router

질문의 특성에 따라 Retriever 또는 Hybrid 가중치를 다르게 선택합니다.

```text
정확한 키워드형 질문 → BM25 비중 확대
자연어·의미형 질문 → Dense 비중 확대
복합 질문 → Hybrid Candidate 확대
다중 근거 질문 → Query Decomposition
```

### 2. Query Decomposition

복합 질문을 여러 개의 하위 질문으로 분리해 각각 검색한 뒤 결과를 통합합니다.

```text
개인정보 국외이전에 해당하는가?
별도 동의가 필요한가?
처리방침 공개만으로 충분한가?
```

### 3. Chunking Evaluation

현재 고정된 Chunking 조건을 확장해 다음 방식을 비교할 예정입니다.

- Chunk Size별 비교
- Overlap 비율별 비교
- 문단 기반 Chunking
- 제목 및 Section 기반 Chunking
- Parent-Child Retrieval
- Semantic Chunking

### 4. Latency and Resource Evaluation

정확도뿐 아니라 실제 서비스 적용을 위한 비용도 함께 비교합니다.

- Query Latency
- Embedding 생성 시간
- Index 생성 시간
- Re-ranking 시간
- Peak Memory
- 모델 크기
- 정확도와 속도의 Trade-off

### 5. Gold Label Support Tool

직접 Labeling 비용을 줄이기 위해 다음 기능을 추가할 수 있습니다.

- 여러 Retriever 결과 자동 Pooling
- LLM 기반 Candidate Pre-labeling
- Human-in-the-loop 검수 UI
- Label 변경 이력 관리
- 평가자 간 일치도 측정

### 6. Domain Expansion

- 법령
- 금융 규정
- 의료 지침
- 기업 내부 규정
- 제품 매뉴얼
- 기술 문서

다양한 도메인에서 같은 Retriever가 일관되게 우수한지 확인할 수 있습니다.

---

## How to Run

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Prepare Corpus

원본 PDF를 다음 경로에 배치합니다.

```text
corpus/
├── privacy/
└── security/
```

---

## 3. Extract and Chunk Documents

```text
notebooks/01_extract_and_chunk.ipynb
```

실행 후 다음 파일이 생성됩니다.

```text
data/chunks.csv
data/pdf_stats.csv
```

---

## 4. Build Gold Label

각 Retriever의 후보를 Pooling한 뒤 직접 검토하여 Gold Label을 구성합니다.

```text
gold/gold_label_final.csv
```

필수 컬럼 예시:

| Column | Description |
|---|---|
| query_id | 질문 ID |
| query | 평가 질문 |
| gold_chunk_id | 정답 Chunk ID |
| relevance | 관련도 |
| source | 정답 문서 |
| page | 정답 페이지 |
| gold_text | 정답 Chunk 본문 |

---

## 5. Run Individual Notebooks

```text
02_bm25_baseline.ipynb
03_evaluate_bm25.ipynb
04_dense_retriever.ipynb
05_final_result_analysis.ipynb
06_hybrid_search.ipynb
07_re_ranker.ipynb
```

---

## 6. Run Full Benchmark

```text
08_gold_label_full_benchmark_functional.ipynb
```

마지막 Cell에서 입력 파일과 설정값을 지정합니다.

```python
GOLD_LABEL_PATH = "../gold/gold_label_final.csv"
CHUNKS_PATH = "../data/chunks.csv"

TOP_K = 10
RELEVANCE_THRESHOLD = 2
SELECT_METRIC = "nDCG@K"
```

이후 전체 Benchmark 함수를 실행합니다.

```python
result = run_full_benchmark(
    gold_label_path=GOLD_LABEL_PATH,
    chunks_path=CHUNKS_PATH,
    top_k=TOP_K,
    relevance_threshold=RELEVANCE_THRESHOLD
)
```

---

## Retrospective

이 프로젝트를 통해 RAG의 검색 성능은 단순히 최신 Dense 모델을 선택하거나 Hybrid Search를 적용하는 것만으로 결정되지 않는다는 점을 확인했습니다.

BM25는 정확한 전문 용어가 포함된 질문에서 여전히 높은 경쟁력을 보였고, Dense Retrieval은 사용자 표현과 문서 표현이 다른 질문에서 강점을 보였습니다.

하지만 BM25와 Dense 결과를 단순히 RRF로 결합한 Hybrid Search가 항상 단일 Dense 모델보다 높은 성능을 기록하지는 않았습니다. Retriever마다 생성한 후보의 품질과 순위가 다르기 때문에, 결합 과정에서 오히려 우수한 순위가 희석될 수 있었습니다.

반면 Hybrid 후보에 Re-ranker를 적용했을 때 Recall@10은 0.9333, nDCG@10은 0.8757로 전체 모델 중 가장 높은 성능을 기록했습니다.

이를 통해 다음 역할 차이를 확인했습니다.

```text
BM25:
정확한 키워드 기반 후보 검색

Dense Retrieval:
표현이 다른 의미 기반 후보 검색

Hybrid Search:
서로 다른 Retriever의 후보 통합

Re-ranker:
후보 안에서 직접 정답 근거를 상위로 재정렬
```

또한 평균 성능이 가장 높은 모델이 모든 질문에서 가장 좋은 모델은 아니었습니다. BGE-M3와 BM25가 다수의 개별 질문에서 최고 점수를 기록했지만, 전체 Recall과 Ranking 안정성에서는 BGE Re-ranker가 가장 우수했습니다.

이 프로젝트의 핵심 결과는 특정 모델 하나를 정답으로 선정한 것이 아니라, **같은 Gold Label과 평가 지표를 사용해 Retriever별 강점, 실패 원인, 개선 효과를 반복적으로 검증할 수 있는 평가 구조를 구축한 것**입니다.

---

## Note

본 프로젝트는 학습 및 포트폴리오 목적으로 진행한 개인 프로젝트입니다.

평가 결과는 현재 사용한 PDF 6개, 30개 질문, Gold Label 및 고정된 Chunking 조건을 기준으로 한 결과입니다.

다른 문서와 질문에서는 모델별 성능 순위가 달라질 수 있으며, 최종 모델은 모든 도메인에 일반화된 절대적인 최고 모델이 아니라 현재 평가 환경에서 가장 높은 성능을 기록한 모델입니다.
