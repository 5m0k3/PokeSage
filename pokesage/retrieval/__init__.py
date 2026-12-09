"""Phase 2c - hybrid retrieval over the RAG chunks (docs/indexing.md).

    question -> [dense search] + [BM25 search] -> fusion -> reranker -> parent sections

Each stage is a small interface with one implementation today, named in configs/retrieval.yaml:

    sparse.py     tokenize()          our tokenizer, used for the index and for queries
    embedder.py   Embedder            question -> vector (precomputed file, or an HTTP embedding server)
    store.py      Store               the database: LanceStore (dense + BM25 + filters)
    rerank.py     Reranker            RuleReranker (hand-written boosts) or NoReranker
    retriever.py  Retriever           ties them together; this is what the agent's search tool will call
    build.py                          chunks.jsonl + embeddings.npy -> the LanceDB table and its indexes
    bench.py                          index checks and retrieval numbers
"""
