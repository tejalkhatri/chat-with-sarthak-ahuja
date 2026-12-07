import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

import config


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that preserves acronyms like PRIME, GDPR, and SGB."""
    return re.findall(r"\w+", text.lower())


def _build_embedder(embed_model: str = config.EMBED_MODEL):
    if config.EMBED_PROVIDER == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=embed_model)
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=embed_model)


class HybridRerankRetriever:
    def __init__(
        self,
        chroma_dir: str = config.CHROMA_DIR,
        chunks_path: Path = config.CHUNKS_OUTPUT,
        collection_name: str = config.COLLECTION_NAME,
        embed_model: str = config.EMBED_MODEL,
        rerank_model: str = config.RERANK_MODEL,
    ) -> None:
        # 1. Dense Vector Store (ChromaDB)
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.client.get_collection(name=collection_name)
        self.embedder = _build_embedder(embed_model)

        # 2. Sparse Keyword Index (BM25)
        raw_chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
        self.chunks = raw_chunks
        self.chunk_map = {c["chunk_id"]: c for c in raw_chunks}

        tokenized_corpus = [tokenize(c["text"]) for c in raw_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 3. Cross-Encoder Re-Ranker
        self.cross_encoder = CrossEncoder(rerank_model)

    def _vector_search(self, query: str, top_k: int = config.TOP_K_CANDIDATES) -> list[str]:
        query_vec = self.embedder.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
        )
        return results["ids"][0]

    def _bm25_search(self, query: str, top_k: int = config.TOP_K_CANDIDATES) -> list[str]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Pair each index with its BM25 score, filter out 0-score matches, sort descending
        scored_indices = [
            (idx, score) for idx, score in enumerate(scores) if score > 0
        ]
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        return [self.chunks[idx]["chunk_id"] for idx, _ in scored_indices[:top_k]]

    def _reciprocal_rank_fusion(
        self,
        vector_ids: list[str],
        bm25_ids: list[str],
        k: int = 60,
        top_k: int = config.TOP_K_CANDIDATES,
    ) -> list[tuple[str, float]]:
        rrf_scores: dict[str, float] = {}

        for rank, cid in enumerate(vector_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return fused[:top_k]

    def retrieve(self, query: str, top_n: int = config.TOP_N_FINAL) -> list[dict]:
        vector_ids = self._vector_search(query, top_k=config.TOP_K_CANDIDATES)
        bm25_ids = self._bm25_search(query, top_k=config.TOP_K_CANDIDATES)
        fused_candidates = self._reciprocal_rank_fusion(
            vector_ids, bm25_ids, top_k=config.TOP_K_CANDIDATES
        )

        if not fused_candidates:
            return []

        # Build (query, candidate_text) pairs for Cross-Encoder scoring
        candidate_ids = [cid for cid, _ in fused_candidates]
        pairs = [(query, self.chunk_map[cid]["text"]) for cid in candidate_ids]
        rerank_scores = self.cross_encoder.predict(pairs)

        # Combine RRF rank, Cross-Encoder score, and full chunk payload
        enriched_results = []
        for rrf_rank, (cid, rrf_score) in enumerate(fused_candidates, start=1):
            chunk = self.chunk_map[cid]
            enriched_results.append(
                {
                    "chunk_id": cid,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "rrf_rank": rrf_rank,
                    "rrf_score": round(float(rrf_score), 5),
                    "rerank_score": float(rerank_scores[rrf_rank - 1]),
                }
            )

        # Sort by Cross-Encoder score descending and assign final rank
        enriched_results.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_results = enriched_results[:top_n]
        for final_rank, item in enumerate(top_results, start=1):
            item["final_rank"] = final_rank

        # Pull the immediately following chunk for the #1 hit so multi-minute explanations never cut off mid-framework
        seen_ids = {item["chunk_id"] for item in top_results}
        if top_results and "_chunk_" in top_results[0]["chunk_id"]:
            prefix, idx_str = top_results[0]["chunk_id"].rsplit("_chunk_", 1)
            next_id = f"{prefix}_chunk_{int(idx_str) + 1}"
            if next_id in self.chunk_map and next_id not in seen_ids:
                nxt = self.chunk_map[next_id]
                top_results.append(
                    {
                        "chunk_id": next_id,
                        "text": nxt["text"],
                        "metadata": nxt["metadata"],
                        "rrf_rank": 99,
                        "rrf_score": 0.0,
                        "rerank_score": top_results[0]["rerank_score"],
                        "final_rank": len(top_results) + 1,
                    }
                )

        return top_results


if __name__ == "__main__":
    retriever = HybridRerankRetriever()
    test_query = "What is the PRIME framework for evaluating whether to build an AI solution?"
    hits = retriever.retrieve(test_query)

    print(f"\nQuery: {test_query}\n")
    for h in hits:
        print(
            f"[Final #{h['final_rank']} | Was RRF #{h['rrf_rank']} | "
            f"Rerank Score: {h['rerank_score']:.3f}] -> {h['chunk_id']} ({h['metadata']['source_file']})"
        )