import time
import json
from pathlib import Path
import chromadb
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_ollama import OllamaEmbeddings
import config


# Seed list of Sarthak Ahuja videos (starting with the Silicon Valley AI video + add 8-10 more URLs here)
VIDEO_URLS = [
    "https://www.youtube.com/watch?v=YeQWcPRdxo4",
]


def format_timestamp(seconds: float) -> str:
    total_sec = int(seconds)
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}" if hours else f"{mins:02d}:{secs:02d}"


def extract_video_id(url: str) -> str:
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    raise ValueError(f"Unsupported YouTube URL format: {url}")


def fetch_video_metadata(url: str) -> dict[str, str]:
    ydl_opts = {"quiet": True, "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        return {
            "video_id": info.get("id", ""),
            "title": info.get("title", "Unknown Title"),
            "channel": info.get("channel", "Sarthak Ahuja"),
            "upload_date": info.get("upload_date", ""),
            "source_file": f"{info.get('id', 'video')}.json",
        }


def fetch_and_chunk_transcript(url: str) -> list[dict]:
    video_id = extract_video_id(url)
    meta = fetch_video_metadata(url)

    ytt_api = YouTubeTranscriptApi()
    transcript_snippets = ytt_api.fetch(video_id)

    chunks: list[dict] = []
    # Store tuples of (start_seconds, clean_text) so overlap preserves exact timestamps
    current_items: list[tuple[float, str]] = []
    current_len = 0
    chunk_idx = 0

    for snippet in transcript_snippets:
        text = snippet.text.replace("\n", " ").strip()
        if not text:
            continue

        current_items.append((float(snippet.start), text))
        current_len += len(text) + 1

        if current_len >= config.CHUNK_SIZE:
            chunk_start_sec = current_items[0][0]
            start_int = int(chunk_start_sec)
            ts_label = format_timestamp(chunk_start_sec)
            ts_url = f"https://www.youtube.com/watch?v={video_id}&t={start_int}s"

            chunk_meta = {
                **meta,
                "timestamp": ts_label,
                "timestamp_url": ts_url,
            }

            body = " ".join(t for _, t in current_items)
            enriched_text = (
                f"Video: {meta['title']} | Timestamp: {ts_label} | Link: {ts_url}\n"
                f"{body}"
            )

            chunks.append(
                {
                    "chunk_id": f"{video_id}_chunk_{chunk_idx}",
                    "text": enriched_text,
                    "metadata": chunk_meta,
                }
            )

            # Retain last 2 (start, text) items so the next chunk's start time is accurate
            current_items = current_items[-2:] if len(current_items) > 2 else []
            current_len = sum(len(t) + 1 for _, t in current_items)
            chunk_idx += 1

    if current_items:
        chunk_start_sec = current_items[0][0]
        start_int = int(chunk_start_sec)
        ts_label = format_timestamp(chunk_start_sec)
        ts_url = f"https://www.youtube.com/watch?v={video_id}&t={start_int}s"
        chunk_meta = {**meta, "timestamp": ts_label, "timestamp_url": ts_url}
        body = " ".join(t for _, t in current_items)
        enriched_text = (
            f"Video: {meta['title']} | Timestamp: {ts_label} | Link: {ts_url}\n"
            f"{body}"
        )
        chunks.append(
            {
                "chunk_id": f"{video_id}_chunk_{chunk_idx}",
                "text": enriched_text,
                "metadata": chunk_meta,
            }
        )

    return chunks

# <--- ADD THIS HELPER RIGHT ABOVE index_to_chroma()
def _build_embedder():
    if config.EMBED_PROVIDER == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=config.EMBED_MODEL)

def index_to_chroma(chunks: list[dict]) -> None:
    if not chunks:  # <--- ADD THESE 3 LINES AT THE TOP OF THE FUNCTION
        print("No chunks extracted; skipping ChromaDB rebuild so existing index is preserved.")
        return

    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(name=config.COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(name=config.COLLECTION_NAME)
    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    embedder = _build_embedder()
    embeddings = embedder.embed_documents(documents)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )



def main() -> None:
    urls_path = Path("data/video_urls.json")
    if urls_path.exists():
        video_entries = json.loads(urls_path.read_text(encoding="utf-8"))
        urls = [v["url"] for v in video_entries]
    else:
        urls = VIDEO_URLS

    cache_dir = Path("data/transcripts")
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []
    succeeded = 0
    seen_urls: set[str] = set()

    for idx, url in enumerate(urls, start=1):
        if url in seen_urls:
            continue
        seen_urls.add(url)

        vid = extract_video_id(url)
        cache_file = cache_dir / f"{vid}.json"

        # 1. Load from local disk cache if already fetched (zero YouTube calls)
        if cache_file.exists():
            video_chunks = json.loads(cache_file.read_text(encoding="utf-8"))
            all_chunks.extend(video_chunks)
            succeeded += 1
            print(f"[{idx}/{len(urls)}] Loaded from cache: {vid} ({len(video_chunks)} chunks)")
            continue

        # 2. Fetch uncached video from YouTube with a polite 4-second delay
        time.sleep(4.0)
        try:
            print(f"[{idx}/{len(urls)}] Fetching & chunking: {url}")
            video_chunks = fetch_and_chunk_transcript(url)
            cache_file.write_text(json.dumps(video_chunks, indent=2), encoding="utf-8")
            all_chunks.extend(video_chunks)
            succeeded += 1
        except Exception as e:
            print(f"  -> Skipped {url} (Reason: {e})")

    # 3. Only rebuild chunks.json and ChromaDB if at least one video succeeded
    if all_chunks:
        config.CHUNKS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        config.CHUNKS_OUTPUT.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
        index_to_chroma(all_chunks)
    else:
        print("No chunks were extracted; existing index was not modified.")

    print(f"\nDone! Indexed {len(all_chunks)} timestamped chunks across {succeeded}/{len(urls)} videos.")
        
if __name__ == "__main__":
    main()