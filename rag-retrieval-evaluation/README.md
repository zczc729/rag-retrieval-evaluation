# RAG Retrieval Evaluation Lab

BM25, Dense Retrieval, Hybrid Search, Re-ranker의 검색 성능을
동일한 Gold Label 기준으로 비교하는 RAG Retrieval Benchmark 프로젝트입니다.

## Evaluation Metrics

- Hit@K
- Recall@K
- Precision@K
- MRR@K
- nDCG@K

## Models

- BM25
- BAAI/bge-m3
- jinaai/jina-embeddings-v3
- RRF Hybrid Search
- BAAI/bge-reranker-v2-m3

## Main Pipeline

```text
PDF Corpus
    ↓
Chunking
    ↓
BM25 / Dense Retrieval
    ↓
RRF Hybrid Search
    ↓
Cross-Encoder Re-ranking
    ↓
Gold Label Evaluation
    ↓
Best Model Selection
    ↓
Failure Case Analysis
```
