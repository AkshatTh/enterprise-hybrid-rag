# Enterprise Hybrid-RAG Benchmark Report

| Experiment | Chunking | Mode | Hit@K | Recall@K | MRR | NDCG@K | Ctx Prec | Ctx Recall | Faithful | Ans Rel | Abstain Acc | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed_dense_baseline | fixed | dense | 1.000 | 1.000 | 0.960 | 0.963 | 0.916 | 0.982 | 0.870 | 0.601 | 1.000 | 12.2 |
| struct_bm25_only | structure_aware | bm25 | 0.982 | 0.972 | 0.937 | 0.934 | 0.883 | 0.926 | 0.833 | 0.666 | 1.000 | 0.8 |
| struct_dense_only | structure_aware | dense | 1.000 | 0.991 | 0.937 | 0.940 | 0.917 | 0.963 | 0.796 | 0.644 | 1.000 | 9.5 |
| struct_hybrid_rrf | structure_aware | hybrid | 1.000 | 1.000 | 0.982 | 0.981 | 0.942 | 0.991 | 0.833 | 0.661 | 1.000 | 11.0 |
| struct_hybrid_rrf_rerank | structure_aware | hybrid_rerank | 0.982 | 0.982 | 0.982 | 0.973 | 0.936 | 0.972 | 0.796 | 0.659 | 1.000 | 513.1 |
