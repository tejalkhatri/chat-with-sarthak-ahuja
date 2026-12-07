import json
from pathlib import Path
import yt_dlp

CHANNEL_VIDEOS_URL = "https://www.youtube.com/@casarthakahuja/videos"
TARGET_COUNT = 25
MIN_DURATION_SEC = 180  # Skip YouTube Shorts (< 3 mins)

# Always include specific flagship episodes regardless of upload date
PINNED_URLS = [
    "https://www.youtube.com/watch?v=YeQWcPRdxo4",
]


def fetch_channel_urls(channel_url: str, limit: int = TARGET_COUNT) -> list[dict]:
    ydl_opts = {
        "quiet": True,
        "extract_flat": "in_playlist",
        "playlistend": limit * 3,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(channel_url, download=False)
        entries = info.get("entries", [])

    selected: list[dict] = []
    seen_ids: set[str] = set()

    # 1. Seed pinned videos first
    for url in PINNED_URLS:
        vid = url.split("v=")[1].split("&")[0]
        seen_ids.add(vid)
        selected.append(
            {
                "video_id": vid,
                "title": "Pinned Flagship Episode",
                "duration_sec": 0,
                "url": f"https://www.youtube.com/watch?v={vid}",
            }
        )

    # 2. Fill remaining slots with recent long-form channel uploads
    for entry in entries:
        video_id = entry.get("id")
        duration = entry.get("duration") or 0
        title = entry.get("title", "Untitled")

        if not video_id or video_id in seen_ids or duration < MIN_DURATION_SEC:
            continue

        seen_ids.add(video_id)
        selected.append(
            {
                "video_id": video_id,
                "title": title,
                "duration_sec": duration,
                "url": f"https://www.youtube.com/watch?v={video_id}",
            }
        )

        if len(selected) >= limit:
            break

    return selected


def main() -> None:
    videos = fetch_channel_urls(CHANNEL_VIDEOS_URL, limit=TARGET_COUNT)
    out_path = Path("data/video_urls.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(videos, indent=2), encoding="utf-8")

    print(f"Saved {len(videos)} long-form video URLs to {out_path}:\n")
    for idx, v in enumerate(videos, start=1):
        mins = int(v["duration_sec"] // 60)
        tag = "PINNED" if mins == 0 else f"{mins}m"
        print(f"{idx:02d}. [{tag}] {v['title']} -> {v['url']}")


if __name__ == "__main__":
    main()