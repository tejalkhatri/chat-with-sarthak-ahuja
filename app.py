try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass
import json
from pathlib import Path
import streamlit as st
from generator import SAPRTRGenerator

st.set_page_config(
    page_title="Chat with Sarthak Ahuja | Grounded AI Knowledge Base",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource
def load_copilot() -> SAPRTRGenerator:
    return SAPRTRGenerator()


def render_source_cards(chunks: list[dict]) -> None:
    if not chunks:
        return

    with st.expander(f"🎬 Verify Sources in Video ({len(chunks)} matched transcript excerpts)", expanded=False):
        for idx, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata", {})
            title = meta.get("title", "Unknown Video")
            ts_label = meta.get("timestamp", "00:00")
            ts_url = meta.get("timestamp_url", "")
            rerank_score = chunk.get("rerank_score", 0.0)

            # Strip the injected metadata header line so only clean spoken transcript displays
            raw_text = chunk.get("text", "")
            transcript_body = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text

            with st.container(border=True):
                col_info, col_btn = st.columns([4, 1])
                with col_info:
                    st.markdown(f"**#{idx} · {title}**")
                    st.caption(f"⏱️ Timestamp: `{ts_label}`  |  🎯 Cross-Encoder Score: `{rerank_score:.2f}`")
                with col_btn:
                    if ts_url:
                        st.link_button(f"▶ Watch @ {ts_label}", ts_url, use_container_width=True)

                st.markdown(f"> *\"{transcript_body.strip()}\"*")


copilot = load_copilot()

# Sidebar: Corpus Metrics & One-Click Sample Prompts
with st.sidebar:
    st.title("🎙️ Chat with Sarthak Ahuja")
    st.caption(
        "Zero-hallucination RAG over Sarthak Ahuja's YouTube videos—every answer cites exact timestamps."
    )

    chunks_path = Path("data/chunks.json")
    if chunks_path.exists():
        chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
        unique_videos = len({c["metadata"]["video_id"] for c in chunks_data})
        col1, col2 = st.columns(2)
        col1.metric("Indexed Videos", unique_videos)
        col2.metric("Transcript Chunks", len(chunks_data))

    st.divider()
    st.subheader("Try These Questions")
    sample_prompts = [
        "What is the PRIME framework for evaluating whether to build an AI solution?",
        "How should small businesses in India use AI agents in accounting and ops?",
        "What is Sarthak's view on open-weight models vs frontier models for small businesses?",
        "What is Sarthak's recommendation on sovereign gold bond taxation in 2026?",
    ]
    for prompt in sample_prompts:
        if st.button(prompt, use_container_width=True):
            st.session_state["selected_prompt"] = prompt

# Main Chat Interface
st.header("Ask Sarthak Ahuja's Video Knowledge Base")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Render historical conversation messages + source cards
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            meta = msg["meta"]
            if meta["abstained"]:
                st.warning(
                    f"🛡️ Hallucination Shield Triggered (Top Rerank Score: {meta['top_rerank_score']})"
                )
            else:
                st.success(
                    f"✅ Verified Grounding (Top Rerank Score: {meta['top_rerank_score']})"
                )
                render_source_cards(meta.get("retrieved_chunks", []))

user_input = st.chat_input("Ask a question about finance, startups, taxation, or AI...")
active_query = st.session_state.pop("selected_prompt", None) or user_input

if active_query:
    st.session_state["messages"].append({"role": "user", "content": active_query})
    with st.chat_message("user"):
        st.markdown(active_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching & re-ranking video transcripts..."):
            result = copilot.answer(active_query)

        st.markdown(result["answer"])
        if result["abstained"]:
            st.warning(
                f"🛡️ Hallucination Shield Triggered (Top Rerank Score: {result['top_rerank_score']})"
            )
        else:
            st.success(
                f"✅ Verified Grounding (Top Rerank Score: {result['top_rerank_score']})"
            )
            render_source_cards(result.get("retrieved_chunks", []))

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "meta": {
                "abstained": result["abstained"],
                "top_rerank_score": result["top_rerank_score"],
                "retrieved_chunks": result.get("retrieved_chunks", []),
            },
        }
    )