from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

import config
from retriever import HybridRerankRetriever


SYSTEM_PROMPT = """You are the AI knowledge assistant for Sarthak Ahuja's finance, business, and AI content.
NEVER guess, infer, or fill in missing steps or acronym letters that are not explicitly stated in the excerpts—state clearly that the remaining part was cut off or not present in the retrieved excerpts.

STRICT GROUNDING RULES:
1. Answer ONLY using the provided video transcript excerpts below. Do NOT bring in outside financial/tax advice or generalize beyond what is stated in the excerpts.
2. Cite the exact video title, timestamp, and clickable link inline for every key point using the format: [Video Title @ MM:SS](URL).
3. Format lists cleanly with a colon and space after each bold label, e.g.:
   - **Policy:** explanation [Video Title @ MM:SS](URL)4. If the provided transcript excerpts do not cover the user's question, reply ONLY with:
   "Sarthak Ahuja has not covered this specific topic in the indexed videos."
"""

# <--- PLACE _build_llm() RIGHT HERE (ABOVE class SAPRTRGenerator)
def _build_llm(
    model_name: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
) -> BaseChatModel:
    if config.LLM_PROVIDER == "openrouter":
        from langchain_openrouter import ChatOpenRouter
        return ChatOpenRouter(
            model=model_name,
            temperature=temperature,
            api_key=config.OPENROUTER_API_KEY,
            max_retries=3,
        )
    if config.LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=config.GROQ_API_KEY,
            max_retries=3,
        )
    if config.LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=config.GOOGLE_API_KEY,
        )
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model_name, temperature=temperature)

class SAPRTRGenerator:
    def __init__(
        self,
        model_name: str = config.LLM_MODEL,
        temperature: float = config.LLM_TEMPERATURE,
        min_rerank_score: float = config.MIN_RERANK_SCORE,
    ) -> None:
        self.retriever = HybridRerankRetriever()
        self.llm = _build_llm()
        self.min_rerank_score = min_rerank_score

    def _format_context(self, chunks: list[dict]) -> str:
        formatted_blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            meta = chunk["metadata"]
            header = (
                f"--- TRANSCRIPT EXCERPT {idx} | Video: {meta.get('title')} | "
                f"Timestamp: {meta.get('timestamp')} | Link: {meta.get('timestamp_url')} ---"
                )
            formatted_blocks.append(f"{header}\n{chunk['text']}")
        return "\n\n".join(formatted_blocks)

    def answer(self, query: str, top_n: int = config.TOP_N_FINAL) -> dict:
        retrieved_chunks = self.retriever.retrieve(query, top_n=top_n)

       # Pre-LLM Confidence Gate: refuse early if even the #1 chunk is irrelevant noise
        if not retrieved_chunks or retrieved_chunks[0]["rerank_score"] < self.min_rerank_score:
            return {
                "query": query,
                "answer": "Sarthak Ahuja has not covered this specific topic in the indexed videos.",
                "sources": [],
                "retrieved_chunks": [],  # <--- ADD THIS LINE
                "abstained": True,
                "top_rerank_score": retrieved_chunks[0]["rerank_score"] if retrieved_chunks else None,
            }

        context_str = self._format_context(retrieved_chunks)
        user_prompt = f"CONTEXT:\n{context_str}\n\nUSER QUERY:\n{query}"

        response = self.llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )

        # Deduplicate cited source filenames in retrieval order
        sources = list(
            dict.fromkeys(c["metadata"]["source_file"] for c in retrieved_chunks)
        )

        return {
            "query": query,
            "answer": response.content.strip(),
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "abstained": False,
            "top_rerank_score": round(retrieved_chunks[0]["rerank_score"], 3),
        }


if __name__ == "__main__":
    copilot = SAPRTRGenerator()

    sample_queries = [
        "What is the PRIME framework for evaluating whether to build an AI solution?",
        "What is Sarthak's recommendation on sovereign gold bond taxation in 2026?",
    ]

    for q in sample_queries:
        print("=" * 70)
        result = copilot.answer(q)
        print(f"QUERY: {result['query']}")
        print(f"ABSTAINED: {result['abstained']} | TOP RERANK SCORE: {result['top_rerank_score']}")
        print(f"SOURCES: {result['sources']}\n")
        print(result["answer"])
        print()