"""Phase 1: Expand corpus from 38 Krish Naik lectures to 100+ lectures across 4 instructors & 3 subjects.

Uses existing Whisper-translated transcripts for Krish Naik (38 Hindi ML lectures)
and fetches timestamped English captions (json3) via yt-dlp for:
  - CampusX (100 Days of Machine Learning, Hindi/Hinglish)
  - StatQuest with Josh Starmer (ML & Statistics, English — held-out instructor)
  - 3Blue1Brown (Neural Networks / Deep Learning, English — held-out instructor & subject)

Outputs:
  data/v2/corpus_v2.pkl        (raw timestamped segments, unified schema)
  data/v2/lectures_meta.json   (lecture-level metadata, URLs, durations, splits)
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "v2"
SUBS_DIR = OUT_DIR / "subs"

PLAYLISTS = [
    {
        "prefix": "cx",
        "instructor": "CampusX",
        "course": "100 Days of Machine Learning",
        "subject": "Classical ML & Feature Engineering",
        "source_language": "hi-en",
        "url": "https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH",
        "limit": 45,
        "target": 40,
    },
    {
        "prefix": "sq",
        "instructor": "StatQuest",
        "course": "Machine Learning",
        "subject": "ML & Statistics",
        "source_language": "en",
        "url": "https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF",
        "limit": 30,
        "target": 25,
    },
    {
        "prefix": "3b",
        "instructor": "3Blue1Brown",
        "course": "Neural Networks",
        "subject": "Deep Learning & Transformers",
        "source_language": "en",
        "url": "https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi",
        "limit": 15,
        "target": 10,
    },
    {
        "prefix": "cb",
        "instructor": "codebasics",
        "course": "Machine Learning Tutorial Python",
        "subject": "Practical ML (Python)",
        "source_language": "en",
        "url": "https://www.youtube.com/playlist?list=PLeo1K3hjS3uvCeTYTeyfe0-rN5r8zn9rw",
        "limit": 35,
        "target": 28,
    },
    {
        "prefix": "ak",
        "instructor": "Andrej Karpathy",
        "course": "Neural Networks: Zero to Hero",
        "subject": "Deep Learning & LLMs",
        "source_language": "en",
        "url": "https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ",
        "limit": 10,
        "target": 8,
    },
]


def load_krish_naik() -> tuple[list[dict], list[dict]]:
    df = pd.read_pickle(ROOT / "chunks.pkl")
    url_map = {}
    raw_urls = (ROOT / "video_urls.txt").read_bytes()
    enc = "utf-16" if raw_urls.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    for line in raw_urls.decode(enc).splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            url_map[str(int(parts[0]))] = parts[1]

    records: list[dict] = []
    meta: list[dict] = []
    for num in sorted(df["number"].unique(), key=int):
        sub = df[df["number"] == num].sort_values("start")
        url = url_map.get(num, "")
        vid_match = re.search(r"v=([A-Za-z0-9_-]{11})", url)
        vid = vid_match.group(1) if vid_match else f"kn_{num}"
        lecture_id = f"kn_{int(num):02d}"
        title = str(sub["title"].iloc[0])
        dur = float(sub["end"].max())
        meta.append(
            {
                "lecture_id": lecture_id,
                "video_id": vid,
                "number": num,
                "instructor": "Krish Naik",
                "course": "ML Course in Hindi",
                "subject": "Classical ML",
                "title": title,
                "url": url,
                "source_language": "hi",
                "transcript_source": "whisper_medium_translate",
                "duration_s": round(dur, 1),
                "n_segments": int(len(sub)),
                "split": "test_in_domain" if int(num) in {4, 9, 14, 19, 25, 31, 36} else (
                    "val" if int(num) in {5, 13, 21, 28, 34} else "train"
                ),
            }
        )
        for _, r in sub.iterrows():
            records.append(
                {
                    "lecture_id": lecture_id,
                    "video_id": vid,
                    "number": num,
                    "instructor": "Krish Naik",
                    "course": "ML Course in Hindi",
                    "subject": "Classical ML",
                    "title": title,
                    "url": url,
                    "source_language": "hi",
                    "transcript_source": "whisper_medium_translate",
                    "start": float(r["start"]),
                    "end": float(r["end"]),
                    "text": str(r["text"]).strip(),
                }
            )
    return records, meta


def parse_json3(path: Path) -> list[tuple[float, float, str]]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    events = data.get("events", [])
    segs = []
    for ev in events:
        if "segs" not in ev:
            continue
        txt = "".join(s.get("utf8", "") for s in ev["segs"])
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt or txt == "[Music]":
            continue
        start = float(ev.get("tStartMs", 0)) / 1000.0
        dur = float(ev.get("dDurationMs", 2500)) / 1000.0
        end = start + max(dur, 0.5)
        segs.append((start, end, txt))
    return segs


def fetch_sub(video_id: str, out_dir: Path) -> tuple[str, list[tuple[float, float, str]], str]:
    existing = sorted(out_dir.glob(f"{video_id}*.json3"))
    if existing:
        return video_id, parse_json3(existing[0]), existing[0].name

    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        subprocess.run(
            [
                "yt-dlp",
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs",
                "en,en-US,en-IN,en-GB,en-orig",
                "--sub-format",
                "json3",
                "-o",
                str(out_dir / f"{video_id}.%(ext)s"),
                url,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception:
        return video_id, [], "timeout"

    files = sorted(out_dir.glob(f"{video_id}*.json3"))
    if not files:
        return video_id, [], "missing"
    # Prefer manual 'en.json3' > 'en-US' > 'en-IN' > auto
    preferred = sorted(files, key=lambda p: (0 if p.name == f"{video_id}.en.json3" else 1, len(p.name)))
    return video_id, parse_json3(preferred[0]), preferred[0].name


def list_playlist(url: str, limit: int) -> list[dict]:
    out = subprocess.check_output(
        ["yt-dlp", "--flat-playlist", "--dump-single-json", "--playlist-end", str(limit), url],
        stderr=subprocess.DEVNULL,
        timeout=60,
        text=True,
    )
    return json.loads(out).get("entries", [])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUBS_DIR.mkdir(parents=True, exist_ok=True)

    all_records, all_meta = load_krish_naik()
    print(f"Loaded Krish Naik: {len(all_meta)} lectures, {len(all_records)} segments")

    for pl in PLAYLISTS:
        print(f"\nFetching playlist: {pl['instructor']} ({pl['course']}) ...")
        entries = [e for e in list_playlist(pl["url"], pl["limit"]) if e and e.get("id")]
        print(f"  Found {len(entries)} entries; downloading captions concurrently...")

        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_sub, e["id"], SUBS_DIR): e for e in entries}
            got = {}
            for f in cf.as_completed(futs):
                vid, segs, src = f.result()
                got[vid] = (segs, src)

        added = 0
        for idx, e in enumerate(entries, 1):
            if added >= pl["target"]:
                break
            vid = e["id"]
            segs, src = got.get(vid, ([], "missing"))
            if len(segs) < 15:
                continue
            added += 1
            lecture_id = f"{pl['prefix']}_{added:02d}"
            title = str(e.get("title") or vid)
            url = f"https://www.youtube.com/watch?v={vid}"
            dur = float(segs[-1][1])

            # Split strategy:
            #   Krish Naik + CampusX + codebasics: train / val / test_in_domain
            #   StatQuest + 3Blue1Brown + Andrej Karpathy: ENTIRELY held-out unseen instructors!
            if pl["prefix"] in ("sq", "3b", "ak"):
                split = "test_unseen_instructor"
            else:
                if added % 7 == 0:
                    split = "test_in_domain"
                elif added % 6 == 0:
                    split = "val"
                else:
                    split = "train"

            all_meta.append(
                {
                    "lecture_id": lecture_id,
                    "video_id": vid,
                    "number": f"{pl['prefix']}_{added:02d}",
                    "instructor": pl["instructor"],
                    "course": pl["course"],
                    "subject": pl["subject"],
                    "title": title,
                    "url": url,
                    "source_language": pl["source_language"],
                    "transcript_source": f"youtube_captions_{src.split('.')[1] if '.' in src else 'en'}",
                    "duration_s": round(dur, 1),
                    "n_segments": len(segs),
                    "split": split,
                }
            )
            for s, t_end, txt in segs:
                all_records.append(
                    {
                        "lecture_id": lecture_id,
                        "video_id": vid,
                        "number": f"{pl['prefix']}_{added:02d}",
                        "instructor": pl["instructor"],
                        "course": pl["course"],
                        "subject": pl["subject"],
                        "title": title,
                        "url": url,
                        "source_language": pl["source_language"],
                        "transcript_source": f"youtube_captions_{src.split('.')[1] if '.' in src else 'en'}",
                        "start": s,
                        "end": t_end,
                        "text": txt,
                    }
                )
        print(f"  Added {added} lectures for {pl['instructor']}")

    df = pd.DataFrame(all_records)
    df.insert(0, "chunk_id", range(len(df)))
    df.to_pickle(OUT_DIR / "corpus_v2.pkl")
    (OUT_DIR / "lectures_meta.json").write_text(json.dumps(all_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print summary
    print("\n=== CORPUS V2 SUMMARY ===")
    print(f"Total lectures: {len(all_meta)} | Total raw segments: {len(df)} | Total hours: {sum(m['duration_s'] for m in all_meta)/3600:.2f}")
    mdf = pd.DataFrame(all_meta)
    print("\nBy instructor:")
    print(mdf.groupby(["instructor", "source_language", "subject"]).agg(lectures=("lecture_id", "count"), hours=("duration_s", lambda s: round(s.sum()/3600, 2))))
    print("\nBy split:")
    print(mdf["split"].value_counts())


if __name__ == "__main__":
    main()
