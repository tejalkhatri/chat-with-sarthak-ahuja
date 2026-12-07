import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Single source of truth for fallback defaults (overridden by .env or st.secrets)
DEFAULTS: dict[str, str] = {
    "LLM_PROVIDER": "ollama",
    "LLM_MODEL": "qwen3:4b",
    "LLM_TEMPERATURE": "0.0",
    "EMBED_PROVIDER": "huggingface",
    "EMBED_MODEL": "BAAI/bge-small-en-v1.5",
    "RERANK_MODEL": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "GROQ_API_KEY": "",
    "GOOGLE_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "DOCS_DIR": "data/transcripts",
    "CHROMA_DIR": "data/chroma_db",
    "CHUNKS_OUTPUT": "data/chunks.json",
    "COLLECTION_NAME": "sarthak_ahuja_kb",
    "CHUNK_SIZE": "1600",
    "CHUNK_OVERLAP": "250",
    "TOP_K_CANDIDATES": "10",
    "TOP_N_FINAL": "7",
    "MIN_RERANK_SCORE": "-2.5",
}


def get_setting(key: str) -> str:
    if (val := os.getenv(key)) is not None:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return DEFAULTS.get(key, "")


# Typed exports so the rest of the codebase stays clean
LLM_PROVIDER = get_setting("LLM_PROVIDER").lower()
LLM_MODEL = get_setting("LLM_MODEL")
LLM_TEMPERATURE = float(get_setting("LLM_TEMPERATURE"))

EMBED_PROVIDER = get_setting("EMBED_PROVIDER").lower()
EMBED_MODEL = get_setting("EMBED_MODEL")
RERANK_MODEL = get_setting("RERANK_MODEL")

GROQ_API_KEY = get_setting("GROQ_API_KEY")
GOOGLE_API_KEY = get_setting("GOOGLE_API_KEY")
OPENROUTER_API_KEY = get_setting("OPENROUTER_API_KEY")

DOCS_DIR = Path(get_setting("DOCS_DIR"))
CHROMA_DIR = get_setting("CHROMA_DIR")
CHUNKS_OUTPUT = Path(get_setting("CHUNKS_OUTPUT"))
COLLECTION_NAME = get_setting("COLLECTION_NAME")

CHUNK_SIZE = int(get_setting("CHUNK_SIZE"))
CHUNK_OVERLAP = int(get_setting("CHUNK_OVERLAP"))
TOP_K_CANDIDATES = int(get_setting("TOP_K_CANDIDATES"))
TOP_N_FINAL = int(get_setting("TOP_N_FINAL"))
MIN_RERANK_SCORE = float(get_setting("MIN_RERANK_SCORE"))