# 🎙️ Chat with Sarthak Ahuja — Zero-Hallucination Video Knowledge Copilot
🚀 **[Launch Live App on Streamlit Community Cloud](https://chat-with-sarthak-ahuja-prcxnydrg4natuwgj4giak.streamlit.app/)**

**A ground-truth Retrieval-Augmented Generation (RAG) system built over Sarthak Ahuja's long-form YouTube episodes—combining Hybrid Search (Dense + BM25), Cross-Encoder Reranking, a Pre-LLM Hallucination Shield, and clickable YouTube timestamp jump links.**

---

## 🎯 Why This Exists (The Problem Statement)

In *The New Money Skill in the AI World* (`@ 12:59`), Chartered Accountant and startup advisor **Sarthak Ahuja** highlighted a core failure mode of off-the-shelf AI wrappers: when creators connect generic chatbots to 2,000+ videos, the model routinely **hallucinates outside the creator's corpus** or blends generic internet advice with domain-specific financial and tax commentary.

For finance, startup structuring, and regulatory insights, an ungrounded answer is worse than no answer. **Chat with Sarthak Ahuja** solves this with an auditable, retrieval-first architecture that:
1. **Retrieves with precision** across exact financial acronyms (`PRIME`, `GDPR`, `SGB`, `OCEN`) and semantic concepts.
2. **Abstains deterministically** when a topic has not been covered in the indexed episodes.
3. **Proves every claim** with expandable transcript source cards and one-click `▶ Watch @ MM:SS` YouTube jump links.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[YouTube Channel @casarthakahuja] -->|yt-dlp + youtube-transcript-api| B[Incremental Disk Cache<br/>data/transcripts/*.json]
    B -->|Timestamp-Preserving Chunker<br/>1600 chars / 250 overlap| C[(ChromaDB Vector Store<br/>Dense Embeddings)]
    B --> D[(BM25 Lexical Index<br/>Exact Term Matching)]

    Q[User Query] --> C
    Q --> D
    C -->|Top-K Dense Candidates| E[Reciprocal Rank Fusion / Deduplication]
    D -->|Top-K Sparse Candidates| E
    E -->|Top-10 Merged Candidates| F[Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2]

    F --> G{Pre-LLM Confidence Gate<br/>Top Score >= MIN_RERANK_SCORE?}
    G -- No (Out-of-Scope) --> H[🛡️ Hallucination Shield<br/>Deterministic Abstention]
    G -- Yes (Grounded) --> I[Strict Grounded LLM Synthesis<br/>Groq / Gemini / Local Ollama]
    I --> J[Streamlit UI + Expandable Video Source Cards<br/>Clickable Watch @ MM:SS Links]
