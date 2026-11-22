import os
import re
import sys
import uuid
import time
import asyncio
import tempfile
import json
import math
import shutil
import subprocess
import urllib.request
import functools
import hashlib
import hmac
import urllib.parse
from html import escape as html_escape
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv
import yt_dlp

load_dotenv()

# Windows consoles/pipes may default to a legacy codepage; printing Chinese log
# lines would then raise UnicodeEncodeError and abort the request.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, ValueError):
        pass

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# Whisper may live on a different provider than the chat LLM (e.g. DeepSeek has no ASR).
WHISPER_API_KEY = os.getenv("WHISPER_API_KEY") or LLM_API_KEY
WHISPER_BASE_URL = os.getenv("WHISPER_BASE_URL") or LLM_BASE_URL
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-1")
# Speech-to-text backend: "local" (asr_server/ in WSL, Qwen3-ASR on GPU),
# "openai" (Whisper API), or "auto" (local when reachable, else OpenAI).
ASR_BACKEND = os.getenv("ASR_BACKEND", "auto").lower()
LOCAL_ASR_URL = os.getenv("LOCAL_ASR_URL", "http://127.0.0.1:9120").rstrip("/")
WHISPER_CHUNK_SECONDS = 10 * 60      # long audio is cut into ≤10 min pieces...
WHISPER_CONCURRENCY = max(1, int(os.getenv("WHISPER_CONCURRENCY", "8")))  # ...sent this many at a time

DATA_DIR = os.getenv("BILISPEED_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")
TRANSCRIPTS_DIR = os.path.join(DATA_DIR, "transcripts")

# Transcripts longer than this (after compaction) are summarized in parts.
# ~60k Chinese chars stays well inside a 128k-token context.
LLM_MAX_INPUT_CHARS = int(os.getenv("LLM_MAX_INPUT_CHARS", "60000"))

client = OpenAI(api_key=WHISPER_API_KEY, base_url=WHISPER_BASE_URL)
async_client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

# ---------------------------------------------------------------------------
# Session store: in-memory cache backed by data/sessions/<id>.json
# shape: { session_id: { id, title, url, platform, video_id, video_key,
#                        summary, subtitles, messages: [user/assistant], created_at } }
# ---------------------------------------------------------------------------
sessions: dict[str, dict] = {}

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _session_path(session_id: str) -> str:
    return os.path.join(SESSIONS_DIR, f"{session_id}.json")


def _get_session(session_id: str) -> dict | None:
    """Return a session from memory, falling back to disk. None if missing/invalid id."""
    if session_id in sessions:
        return sessions[session_id]
    if not _SESSION_ID_RE.match(session_id):
        return None
    try:
        with open(_session_path(session_id), "r", encoding="utf-8") as f:
            session = json.load(f)
    except (OSError, ValueError):
        return None
    sessions[session_id] = session
    return session


def _save_session(session_id: str) -> None:
    session = sessions.get(session_id)
    if session is None:
        return
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    tmp = _session_path(session_id) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False)
    os.replace(tmp, _session_path(session_id))


def _list_sessions() -> list[dict]:
    """Lightweight metadata for every stored session, newest first."""
    items: dict[str, dict] = {}
    if os.path.isdir(SESSIONS_DIR):
        for fname in os.listdir(SESSIONS_DIR):
            if not fname.endswith(".json"):
                continue
            sid = fname[:-5]
            s = _get_session(sid)
            if s:
                items[sid] = s
    for sid, s in sessions.items():
        items.setdefault(sid, s)
    out = [
        {
            "id": sid,
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "platform": s.get("platform"),
            "video_key": s.get("video_key"),
            "created_at": s.get("created_at", 0),
        }
        for sid, s in items.items()
    ]
    out.sort(key=lambda x: x["created_at"], reverse=True)
    return out


def _transcript_path(video_key: str) -> str:
    return os.path.join(TRANSCRIPTS_DIR, re.sub(r"[^A-Za-z0-9_-]", "_", video_key) + ".txt")


def _load_transcript(video_key: str | None) -> str:
    """Previously obtained transcript for this video ('' if none) — saves re-transcribing."""
    if not video_key:
        return ""
    try:
        with open(_transcript_path(video_key), "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    return text if _looks_like_transcript(text) else ""   # ignore junk from older versions


def _save_transcript(video_key: str | None, text: str) -> None:
    if not video_key or not _looks_like_transcript(text):
        return
    try:
        os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
        with open(_transcript_path(video_key), "w", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        print(f"[warn] failed to cache transcript: {e}")


def _video_key(url: str) -> str | None:
    """Stable cache key for a video URL: 'bili:BVxxx:p' / 'yt:<id>'. None if unrecognised."""
    m = re.search(r"(BV[0-9A-Za-z]{10})", url)
    if m:
        p = re.search(r"[?&]p=(\d+)", url)
        return f"bili:{m.group(1)}:{p.group(1) if p else '1'}"
    m = re.search(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|embed/|shorts/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if m:
        return f"yt:{m.group(1)}"
    return None


def _platform_of(url: str) -> str | None:
    if re.search(r"bilibili\.com|b23\.tv", url, re.I):
        return "bilibili"
    if re.search(r"youtube\.com|youtu\.be", url, re.I):
        return "youtube"
    return None


_PLATFORM_LABEL = {"bilibili": "B站", "youtube": "YouTube"}


def _fmt_ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    s = max(0, int(seconds))
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Subtitle parsers  (all return "[HH:MM:SS] text" lines joined by \n)
# ---------------------------------------------------------------------------

def parse_srt(text: str) -> str:
    """Parse SRT, return timestamped lines."""
    blocks = []
    current_ts = None
    current_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if re.match(r'^\d+$', line):
            continue
        m = re.match(r'^(\d{2}:\d{2}:\d{2})[,\.]', line)
        if m:
            if current_ts is not None and current_lines:
                blocks.append(f"[{current_ts}] {' '.join(current_lines)}")
            current_ts = m.group(1)
            current_lines = []
            continue
        if line:
            current_lines.append(line)
    if current_ts is not None and current_lines:
        blocks.append(f"[{current_ts}] {' '.join(current_lines)}")
    # Fallback: no timestamps found — return stripped plain text
    if not blocks:
        plain = [l.strip() for l in text.splitlines()
                 if l.strip() and not re.match(r'^\d+$', l.strip())]
        return " ".join(plain)
    return "\n".join(blocks)


def parse_vtt(text: str) -> str:
    """Parse WebVTT, return timestamped lines."""
    blocks = []
    current_ts = None
    current_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("WEBVTT") or line.startswith("NOTE"):
            continue
        m = re.match(r'^(?:(\d+):)?(\d{2}):(\d{2})\.\d+\s*-->', line)
        if m:
            if current_ts is not None and current_lines:
                blocks.append(f"[{current_ts}] {' '.join(current_lines)}")
            h = int(m.group(1) or 0)
            mins = int(m.group(2))
            s = int(m.group(3))
            current_ts = f"{h:02d}:{mins:02d}:{s:02d}"
            current_lines = []
            continue
        if line:
            current_lines.append(line)
    if current_ts is not None and current_lines:
        blocks.append(f"[{current_ts}] {' '.join(current_lines)}")
    return "\n".join(blocks)


def parse_json3(text: str) -> str:
    """Parse YouTube/Bilibili json3 subtitle format, return timestamped lines."""
    try:
        data = json.loads(text)
        events = data.get("events", [])
        parts = []
        for event in events:
            ts = _fmt_ts(event.get("tStartMs", 0) / 1000)
            segs = event.get("segs", [])
            line_parts = [seg.get("utf8", "") for seg in segs
                          if seg.get("utf8") and seg.get("utf8") != "\n"]
            if line_parts:
                parts.append(f"[{ts}] {''.join(line_parts)}")
        return "\n".join(parts)
    except Exception:
        return text


def parse_bili_json(text: str) -> str:
    """Parse Bilibili's native JSON subtitle format, return timestamped lines."""
    try:
        data = json.loads(text)
        body = data.get("body", [])
        parts = []
        for item in body:
            content = item.get("content", "")
            if content:
                ts = _fmt_ts(item.get("from", 0))
                parts.append(f"[{ts}] {content}")
        return "\n".join(parts)
    except Exception:
        return text


def _parse_subtitle_file(path: str) -> str:
    """Detect format by extension and parse."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    lower = path.lower()
    if lower.endswith(".srt"):
        return parse_srt(text)
    if lower.endswith(".vtt"):
        return parse_vtt(text)
    if lower.endswith(".json3"):
        return parse_json3(text)
    if lower.endswith(".json"):
        return parse_bili_json(text)
    return parse_srt(text)


def _decode_subtitle(data: str, ext: str) -> str:
    """Decode subtitle string based on format extension, with auto-detection fallback."""
    ext = (ext or "").lower()
    if ext == "srt":
        return parse_srt(data)
    if ext == "vtt":
        return parse_vtt(data)
    if ext == "json3":
        return parse_json3(data)
    if ext == "json":
        # Could be bili JSON or json3 — try both
        parsed = None
        try:
            parsed = json.loads(data)
        except Exception:
            pass
        if parsed is not None:
            if "events" in parsed:
                return parse_json3(data)
            if "body" in parsed:
                return parse_bili_json(data)
        return parse_srt(data)
    # Auto-detect from content
    stripped = data.strip()
    if stripped.startswith("WEBVTT"):
        return parse_vtt(data)
    if stripped.startswith("{"):
        try:
            parsed = json.loads(data)
            if "events" in parsed:
                return parse_json3(data)
            if "body" in parsed:
                return parse_bili_json(data)
        except Exception:
            pass
    return parse_srt(data)


def _extract_from_info_dict(info: dict) -> str:
    """
    Download subtitle content from URLs/data stored in the yt-dlp info dict.
    Tries all available languages; order follows the video's declared language.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.bilibili.com/",
    }

    for source_key, lang in _subtitle_candidates(info):
        entries = (info.get(source_key) or {}).get(lang)
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list):
            continue

        def fmt_priority(e):
            return {"json3": 0, "srt": 1, "vtt": 2, "json": 3}.get(e.get("ext", ""), 9)

        for entry in sorted(entries, key=fmt_priority):
            # In-memory data (Bilibili extractor often stores inline)
            raw = entry.get("data") or ""
            if raw and raw.strip():
                text = _decode_subtitle(raw, entry.get("ext", ""))
                if _looks_like_transcript(text):
                    print(f"[info] subtitle from in-memory data ({source_key}/{lang}, {entry.get('ext')})")
                    return text

            sub_url = entry.get("url", "")
            if not sub_url:
                continue
            try:
                req = urllib.request.Request(sub_url, headers=headers)
                with urllib.request.urlopen(req, timeout=20) as r:
                    raw = r.read().decode("utf-8", errors="ignore")
                text = _decode_subtitle(raw, entry.get("ext", ""))
                if _looks_like_transcript(text):
                    print(f"[info] subtitle via URL ({source_key}/{lang}, {entry.get('ext')})")
                    return text
                print(f"[warn] {source_key}/{lang} ({entry.get('ext')}) is not a usable transcript, skipping")
            except Exception as e:
                print(f"[warn] subtitle URL failed ({lang}): {e}")
    return ""


# Tracks yt-dlp lists under "subtitles" that are not subtitles: YouTube live-chat
# replays (whose URL returns an HTML page) and Bilibili danmaku.
_NON_SUBTITLE_TRACKS = {"live_chat", "danmaku", "comments", "rechat"}
_TRANSCRIPT_LINE_RE = re.compile(r"^\[\d{2}:\d{2}:\d{2}\] ")


def _looks_like_transcript(text: str) -> bool:
    """True if text is parsed subtitle output: mostly "[HH:MM:SS] ..." lines.
    Guards against raw HTML/JSON slipping through a parser's fallback path."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return False
    timed = sum(1 for l in lines if _TRANSCRIPT_LINE_RE.match(l))
    return timed >= max(1, len(lines) // 2)


def _subtitle_candidates(info: dict) -> list[tuple[str, str]]:
    """(source, lang) pairs in the order to try them.

    Preferred languages first — manual subtitles, then auto captions (YouTube's
    "<lang>-orig" is the original-language ASR; plain "<lang>" may be a machine
    translation) — and only then whatever else exists.
    """
    video_lang = (info.get("language") or "").lower()
    if video_lang.startswith("zh"):
        # The declared variant first (e.g. zh-Hant): its "-orig" track is the real recognition
        preferred = list(dict.fromkeys([video_lang, "zh-CN", "zh-Hans", "zh", "ai-zh", "en"]))
    elif video_lang.startswith("en"):
        preferred = ["en", "en-US", "en-GB", "zh-CN", "zh-Hans", "zh", "ai-zh"]
    else:
        preferred = [l for l in (video_lang, "zh-CN", "zh-Hans", "zh", "ai-zh", "en") if l]

    def available(source: str) -> list[str]:
        return [l for l in (info.get(source) or {}) if l not in _NON_SUBTITLE_TRACKS]

    manual, auto = available("subtitles"), available("automatic_captions")
    # YouTube runs ASR in the language it *detects* ("<lang>-orig") and machine-translates
    # every other auto track from that. When it detects the wrong language (Chinese audio
    # recognised as English), all auto tracks are garbage — better to transcribe locally.
    base = video_lang.split("-")[0]
    orig_bases = {l[:-len("-orig")].split("-")[0].lower() for l in auto if l.endswith("-orig")}
    if base and orig_bases and base not in orig_bases:
        print(f"[warn] auto captions were recognised as {sorted(orig_bases)} but the video is "
              f"{video_lang!r}; ignoring them (local transcription will be used)")
        auto = []
    by_lower = {l.lower(): l for l in manual + auto}   # match "zh-hant" to "zh-Hant"
    preferred = [by_lower.get(p.lower(), p) for p in preferred]
    auto_preferred = [by_lower.get(x.lower(), x) for x in [f"{p}-orig" for p in preferred] + preferred]
    order: list[tuple[str, str]] = []
    order += [("subtitles", l) for l in preferred if l in manual]
    order += [("automatic_captions", l) for l in auto_preferred if l in auto]
    order += [("subtitles", l) for l in manual]
    order += [("automatic_captions", l) for l in auto if l.endswith("-orig")]
    seen, result = set(), []
    for item in order:
        if item not in seen:
            seen.add(item)
            result.append(item)
    print(f"[info] video language={video_lang!r}; subtitle candidates: {result[:5]}"
          f"{' …' if len(result) > 5 else ''} (manual={len(manual)}, auto={len(auto)})")
    return result


# ---------------------------------------------------------------------------
# Subtitle extraction
# ---------------------------------------------------------------------------

_BILI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com/",
}

_BROWSERS = ("chrome", "edge", "firefox", "chromium")


@functools.lru_cache()
def _bili_cookie_file() -> str | None:
    """Netscape cookie file for a logged-in Bilibili session, or None.

    Bilibili only returns its AI-generated subtitles (ai-zh) to logged-in users, and
    with them most videos need no audio download at all. Configure either
    BILI_COOKIES_FILE (exported cookies.txt) or BILI_SESSDATA (the SESSDATA cookie).
    """
    path = os.getenv("BILI_COOKIES_FILE", "").strip()
    if path and os.path.isfile(path):
        return path
    sessdata = os.getenv("BILI_SESSDATA", "").strip()
    if not sessdata:
        return None
    path = os.path.join(DATA_DIR, "bili_cookies.txt")
    os.makedirs(DATA_DIR, exist_ok=True)
    expires = int(time.time()) + 180 * 86400
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Netscape HTTP Cookie File\n")
        f.write(f".bilibili.com\tTRUE\t/\tTRUE\t{expires}\tSESSDATA\t{sessdata}\n")
    return path


def _bili_cookie_opts() -> dict:
    path = _bili_cookie_file()
    return {"cookiefile": path} if path else {}


def _ydl_opts_variants(base: dict):
    """Yield base opts first, then variants with browser cookies as 412 fallback."""
    yield base
    for browser in _BROWSERS:
        yield {**base, "cookiesfrombrowser": (browser,)}


def _is_bili_retryable(err: str) -> bool:
    """Return True for Bilibili errors that may resolve with browser cookies or a brief pause."""
    return any(code in err for code in ("412", "514", "Precondition Failed", "Frequency Capped"))


def _ydl_extract_info(url: str, base_opts: dict) -> dict:
    """extract_info with automatic retry using browser cookies on 412/514."""
    last_exc = None
    for i, opts in enumerate(_ydl_opts_variants(base_opts)):
        if i > 0:
            time.sleep(2)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(url, download=False)
        except Exception as e:
            if i == 0 and not _is_bili_retryable(str(e)):
                raise
            browser = opts.get("cookiesfrombrowser", ("none",))[0]
            print(f"[warn] ydl extract_info failed (browser={browser}): {e}")
            last_exc = e
    raise last_exc


def _ydl_download(url: str, base_opts: dict) -> None:
    """ydl.download with automatic retry using browser cookies on 412/514."""
    last_exc = None
    for i, opts in enumerate(_ydl_opts_variants(base_opts)):
        if i > 0:
            time.sleep(2)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            return
        except Exception as e:
            if i == 0 and not _is_bili_retryable(str(e)):
                raise
            browser = opts.get("cookiesfrombrowser", ("none",))[0]
            print(f"[warn] ydl download failed (browser={browser}): {e}")
            last_exc = e
    raise last_exc


def _extract_subtitles_sync(url: str):
    """Blocking subtitle extraction; run via executor."""
    # ── Step 1: extract info (no file writing) ────────────────────────────
    base_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "http_headers": _BILI_HEADERS,
        **_bili_cookie_opts(),
    }
    info = _ydl_extract_info(url, base_opts)
    title = info.get("title", "未知标题")
    # Resolved URL matters for short links (b23.tv) — the frontend needs the BV id.
    resolved = info.get("webpage_url") or url
    meta = {"title": title, "url": resolved, "platform": _platform_of(resolved) or _platform_of(url)}

    # ── Debug: one line per subtitle source yt-dlp found ─────────────────
    for source_key in ["subtitles", "automatic_captions"]:
        langs = list((info.get(source_key) or {}).keys())
        print(f"[debug] {source_key}: {len(langs)} langs {langs[:12]}{' …' if len(langs) > 12 else ''}")

    # ── Step 2: try to get subtitle text from the info dict ───────────────
    subtitle_text = _extract_from_info_dict(info)
    if subtitle_text.strip():
        return meta, subtitle_text

    # ── Step 3: fallback — let yt-dlp write files (needs no ffmpeg) ───────
    print("[info] info-dict extraction empty, trying file-based fallback...")
    with tempfile.TemporaryDirectory() as tmpdir:
        outtmpl = os.path.join(tmpdir, "video.%(ext)s")
        ydl_opts2 = {
            "skip_download": True,
            "writesubtitles": True,
            # Real subtitle tracks only. Auto captions were already judged above, and asking
            # for all of them (YouTube lists ~150 translations) gets the IP rate-limited (429).
            "writeautomaticsub": False,
            "subtitleslangs": ["all", *(f"-{t}" for t in _NON_SUBTITLE_TRACKS)],
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "http_headers": _BILI_HEADERS,
            **_bili_cookie_opts(),
        }
        try:
            _ydl_download(url, ydl_opts2)
        except Exception as e:
            # A failed fallback must not abort the job: no subtitles -> local transcription
            print(f"[warn] subtitle file fallback failed, will transcribe audio instead: {e}")
            return meta, ""

        all_files = os.listdir(tmpdir)
        print(f"[info] yt-dlp wrote {len(all_files)} file(s): {all_files}")

        candidates = []
        for fname in all_files:
            lower = fname.lower()
            if any(lower.endswith(ext) for ext in (".srt", ".vtt", ".json3", ".json")):
                candidates.append(os.path.join(tmpdir, fname))

        # Skip non-subtitle tracks written as files too (e.g. video.live_chat.json)
        candidates = [c for c in candidates
                      if not any(f".{t}." in os.path.basename(c).lower() for t in _NON_SUBTITLE_TRACKS)]
        if candidates:
            def sort_key(p):
                for i, ext in enumerate([".srt", ".vtt", ".json3", ".json"]):
                    if p.lower().endswith(ext):
                        return i
                return 99

            candidates.sort(key=sort_key)
            subtitle_text = _parse_subtitle_file(candidates[0])
            if _looks_like_transcript(subtitle_text):
                print(f"[info] parsed subtitle from file: {os.path.basename(candidates[0])}")
                return meta, subtitle_text

    return meta, ""


_AUDIO_FORMAT = "worstaudio[ext=m4a]/worstaudio[ext=webm]/worstaudio/worst"
DOWNLOAD_CONNECTIONS = max(1, int(os.getenv("DOWNLOAD_CONNECTIONS", "8")))
_MIN_PARALLEL_BYTES = 4 * 1024 * 1024


def _http_get(url: str, headers: dict, byte_range: tuple[int, int] | None = None, timeout: int = 30):
    h = dict(headers)
    if byte_range:
        h["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)


def _parallel_download(media_url: str, headers: dict, dest: str, connections: int) -> bool:
    """Download with several Range requests at once (CDNs such as Bilibili's throttle
    each connection). Returns False — without raising — if the server can't do ranges,
    so the caller can fall back to a normal download."""
    try:
        with _http_get(media_url, headers, (0, 0)) as r:
            total = int((r.headers.get("Content-Range") or "").rsplit("/", 1)[-1])
            if r.status != 206:
                return False
    except Exception:
        return False
    if total < _MIN_PARALLEL_BYTES:
        return False

    n = min(connections, max(1, total // (2 * 1024 * 1024)))
    step = math.ceil(total / n)
    ranges = [(i * step, min(total, (i + 1) * step) - 1) for i in range(n)]
    with open(dest, "wb") as f:
        f.truncate(total)
    write_lock = threading.Lock()
    done_bytes = [0]
    t0 = time.time()

    def fetch(rng: tuple[int, int]) -> None:
        start, end = rng
        for attempt in range(4):
            pos = start
            try:
                with _http_get(media_url, headers, (pos, end), timeout=60) as r:
                    if r.status != 206:
                        raise IOError(f"HTTP {r.status} for ranged request")
                    while pos <= end:
                        chunk = r.read(256 * 1024)
                        if not chunk:
                            break
                        with write_lock, open(dest, "r+b") as f:
                            f.seek(pos)
                            f.write(chunk)
                        pos += len(chunk)
                        done_bytes[0] += len(chunk)
                if pos > end:
                    return
                start = pos  # resume where the connection dropped
            except Exception as e:
                start = pos
                if attempt == 3:
                    raise
                print(f"[warn] range {start}-{end} retry {attempt + 1}: {e}")
                time.sleep(1 + attempt)
        raise IOError(f"range {start}-{end} incomplete")

    try:
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(fetch, ranges))
    except Exception as e:
        # The file was pre-sized with zeros; leaving it behind makes yt-dlp think the
        # download already finished (it skips existing files) -> a corrupt "audio" file.
        print(f"[warn] parallel download failed ({e}); falling back to a normal download")
        try:
            os.remove(dest)
        except OSError:
            pass
        return False
    secs = time.time() - t0
    print(f"[info] 多线程下载完成：{total / 2**20:.1f} MB / {secs:.1f}s "
          f"({total / 2**20 / max(secs, 1e-6):.1f} MB/s, {n} 连接)")
    return os.path.getsize(dest) == total


def _download_audio_sync(url: str, tmpdir: str) -> str:
    """Download lowest-quality audio to tmpdir. Returns file path or ''."""
    base_opts = {
        # worstaudio = smallest file; speech recognition doesn't need quality
        "format": _AUDIO_FORMAT,
        "quiet": True,
        "no_warnings": True,
        "http_headers": _BILI_HEADERS,
        **_bili_cookie_opts(),
    }
    # Fast path: resolve the media URL and fetch it over several connections
    try:
        info = _ydl_extract_info(url, base_opts)
        fmt = (info.get("requested_formats") or [info])[0]
        media_url = fmt.get("url")
        ext = fmt.get("ext") or "m4a"
        if media_url and fmt.get("protocol", "https") in ("http", "https"):
            headers = {**_BILI_HEADERS, **(fmt.get("http_headers") or {})}
            dest = os.path.join(tmpdir, f"audio.{ext}")
            if _parallel_download(media_url, headers, dest, DOWNLOAD_CONNECTIONS):
                return dest
            if os.path.exists(dest):
                os.remove(dest)
    except Exception as e:
        print(f"[warn] parallel download unavailable, falling back to yt-dlp: {e}")
    # Never hand yt-dlp a leftover partial file: it would skip the download and keep it
    for f in os.listdir(tmpdir):
        if f.startswith("audio."):
            os.remove(os.path.join(tmpdir, f))

    _ydl_download(url, {**base_opts, "outtmpl": os.path.join(tmpdir, "audio.%(ext)s")})

    AUDIO_EXTS = {".m4a", ".webm", ".mp3", ".ogg", ".opus", ".wav", ".aac", ".flac"}
    audio_files = [
        f for f in os.listdir(tmpdir)
        if os.path.splitext(f)[1].lower() in AUDIO_EXTS
    ]
    if not audio_files:
        return ""
    return os.path.join(tmpdir, audio_files[0])


@functools.lru_cache()
def _find_ffmpeg() -> tuple[str, str]:
    """Return (ffmpeg_path, ffprobe_path). Raises FileNotFoundError if not found."""
    # 1. Try PATH
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe

    # 2. Try yt_dlp's internal ffmpeg finder
    try:
        from yt_dlp.postprocessor.ffmpeg import FFmpegPostProcessor
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            pp = FFmpegPostProcessor(ydl)
        if pp.available:
            base = os.path.dirname(pp._paths.get("ffmpeg", ""))
            fb = os.path.join(base, "ffprobe") or shutil.which("ffprobe")
            return pp._paths["ffmpeg"], (fb or shutil.which("ffprobe") or "ffprobe")
    except Exception:
        pass

    # 3. Common Windows install locations
    for base in [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Program Files (x86)\ffmpeg\bin",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages"),
    ]:
        ff = os.path.join(base, "ffmpeg.exe")
        fp = os.path.join(base, "ffprobe.exe")
        if os.path.isfile(ff):
            return ff, fp if os.path.isfile(fp) else ff

    raise FileNotFoundError(
        "找不到 ffmpeg，请安装后重试：winget install ffmpeg  或  https://ffmpeg.org/download.html"
    )


def _get_audio_duration(audio_path: str) -> float:
    """Return audio duration in seconds using ffprobe."""
    _, ffprobe = _find_ffmpeg()
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def _whisper_transcribe_file(audio_path: str, time_offset: float = 0.0) -> str:
    """Send a single audio file (must be <=25 MB) to Whisper and return timestamped lines."""
    with open(audio_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model=WHISPER_MODEL,
            file=f,
            response_format="verbose_json",
        )
    segments = getattr(result, "segments", None) or []
    lines = []
    for seg in segments:
        start = (seg["start"] if isinstance(seg, dict) else seg.start) + time_offset
        txt = (seg["text"] if isinstance(seg, dict) else seg.text).strip()
        if txt:
            lines.append(f"[{_fmt_ts(start)}] {txt}")
    return "\n".join(lines)


def _whisper_transcribe_sync(audio_path: str) -> str:
    """Send audio file to OpenAI Whisper and return transcript text.
    Automatically splits files larger than 24 MB into chunks."""
    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"[info] Whisper: uploading {os.path.basename(audio_path)} ({size_mb:.1f} MB)")

    if size_mb <= 24:
        text = _whisper_transcribe_file(audio_path)
        print(f"[whisper] 转录完成，共 {len(text)} 字符，前300字：\n{text[:300]}\n---")
        return text

    # File too large — split into chunks. Short chunks transcribed concurrently
    # finish far sooner than a few long ones sent one after another.
    duration = _get_audio_duration(audio_path)
    num_chunks = max(math.ceil(size_mb / 24), math.ceil(duration / WHISPER_CHUNK_SECONDS))
    chunk_duration = duration / num_chunks
    print(f"[info] Whisper: 文件过大，分 {num_chunks} 段并行转录（每段约 {chunk_duration/60:.1f} 分钟，"
          f"同时 {WHISPER_CONCURRENCY} 段）")

    ext = os.path.splitext(audio_path)[1]
    tmpdir = os.path.dirname(audio_path)

    ffmpeg, _ = _find_ffmpeg()
    chunks: list[tuple[str, float]] = []
    for i in range(num_chunks):
        start = i * chunk_duration
        chunk_path = os.path.join(tmpdir, f"chunk_{i:03d}{ext}")
        subprocess.run(
            [
                ffmpeg, "-y", "-ss", str(start), "-t", str(chunk_duration),
                "-i", audio_path, "-c", "copy", chunk_path,
            ],
            capture_output=True, check=True,
        )
        chunks.append((chunk_path, start))

    done = 0

    def work(item: tuple[str, float]) -> str:
        nonlocal done
        text = _whisper_transcribe_file(item[0], time_offset=item[1])
        done += 1
        print(f"[info] Whisper: 已完成 {done}/{num_chunks} 段")
        return text

    # map() keeps chunk order, so timestamps stay sorted
    with ThreadPoolExecutor(max_workers=WHISPER_CONCURRENCY) as pool:
        parts = list(pool.map(work, chunks))

    text = "\n".join(p for p in parts if p)
    print(f"[whisper] 转录完成，共 {len(text)} 字符，前300字：\n{text[:300]}\n---")
    return text


# ---------------------------------------------------------------------------
# Local ASR (asr_server/server.py running in WSL)
# ---------------------------------------------------------------------------

def _local_asr_available() -> bool:
    try:
        with urllib.request.urlopen(f"{LOCAL_ASR_URL}/health", timeout=5) as r:
            return bool(json.load(r).get("ok"))
    except Exception:
        return False


def _to_wsl_path(path: str) -> str:
    """C:\\Users\\x\\a.wav -> /mnt/c/Users/x/a.wav (WSL sees Windows drives there)."""
    path = os.path.abspath(path)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    if not m:
        return path.replace("\\", "/")
    return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")


def _local_transcribe_sync(audio_path: str, on_progress=None) -> str:
    """Transcribe via the local ASR service. on_progress(done, total) is called from this thread."""
    ffmpeg, _ = _find_ffmpeg()
    wav_path = os.path.splitext(audio_path)[0] + ".16k.wav"
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", wav_path],
        capture_output=True, check=True,
    )
    req = urllib.request.Request(
        f"{LOCAL_ASR_URL}/transcribe",
        data=json.dumps({"path": _to_wsl_path(wav_path)}).encode(),
        headers={"Content-Type": "application/json"},
    )
    result = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(f"本地转写失败: {item['error']}")
            if "progress" in item and on_progress:
                on_progress(item["progress"], item["total"])
            if "segments" in item:
                result = item
    if result is None:
        raise RuntimeError("本地转写服务没有返回结果")
    print(f"[asr] 本地转写 {result.get('audio_secs')}s 音频，用时 {result.get('secs')}s")
    text = "\n".join(f"[{_fmt_ts(s['start'])}] {s['text']}" for s in result["segments"])
    print(f"[asr] 转录完成，共 {len(text)} 字符，前300字：\n{text[:300]}\n---")
    return text


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="BiliSpeed – Video Summarizer")


# ---------------------------------------------------------------------------
# Access control. Requests addressed to this machine (localhost) are trusted;
# anything else — Tailscale serve/funnel, LAN — must present the access token,
# via the login cookie (browser / installed PWA) or "Authorization: Bearer"
# (iOS Shortcut). Without BILISPEED_ACCESS_TOKEN, non-local access is refused.
# ---------------------------------------------------------------------------

ACCESS_TOKEN = os.getenv("BILISPEED_ACCESS_TOKEN", "").strip()
_AUTH_COOKIE = "bilispeed_auth"
_LOCAL_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}
# Fetched by browsers without cookies (manifest, icons) or needed to log in
_PUBLIC_PREFIXES = ("/login", "/manifest.webmanifest", "/favicon.ico", "/static/icons/")


_LOOPBACK_PEERS = {"127.0.0.1", "::1", "localhost"}


def _is_local_request(request: Request) -> bool:
    """A request typed into a browser on this PC. All three must hold:
    - the TCP peer is loopback (a LAN device can't fake this — the Host header alone can be forged);
    - no X-Forwarded-For (Tailscale serve/funnel connect from 127.0.0.1 too, but always add it);
    - the Host names this machine (proxied requests keep the public *.ts.net host).
    """
    peer = (request.client.host if request.client else "") or ""
    host = (request.url.hostname or "").strip("[]").lower()
    return (peer in _LOOPBACK_PEERS and host in _LOCAL_HOSTNAMES
            and "x-forwarded-for" not in request.headers)


# Failed logins per client, like the Log app: after MAX_FAILS wrong tokens within the window,
# further wrong attempts from that client get 429. A correct token always works, so a
# stranger can't lock the owner out.
_LOGIN_MAX_FAILS = 10
_LOGIN_WINDOW = 15 * 60
_login_fails: dict[str, list[float]] = {}


def _client_key(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "?")


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",                 # no clickjacking via framing this app
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def _cookie_value() -> str:
    # Store a digest rather than the token itself
    return hashlib.sha256(f"bilispeed:{ACCESS_TOKEN}".encode()).hexdigest()


def _is_authorized(request: Request) -> bool:
    if not ACCESS_TOKEN:
        return False
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer ") and hmac.compare_digest(auth[7:].strip(), ACCESS_TOKEN):
        return True
    cookie = request.cookies.get(_AUTH_COOKIE, "")
    return bool(cookie) and hmac.compare_digest(cookie, _cookie_value())


@app.middleware("http")
async def access_control(request: Request, call_next):
    path = request.url.path
    if _is_local_request(request) or path.startswith(_PUBLIC_PREFIXES) or _is_authorized(request):
        response = await call_next(request)
        for k, v in _SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        return response
    if not ACCESS_TOKEN:
        return JSONResponse({"detail": "远程访问未开启：请在 .env 设置 BILISPEED_ACCESS_TOKEN。"}, status_code=403)
    if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
        target = path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse("/login?next=" + urllib.parse.quote(target, safe=""), status_code=303)
    return JSONResponse({"detail": "需要登录"}, status_code=401)


def _safe_next(target: str) -> str:
    # Only same-site relative paths, never "//evil.com"
    return target if target.startswith("/") and not target.startswith("//") else "/"


_LOGIN_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>登录 – BiliSpeed</title>
<link rel="manifest" href="/manifest.webmanifest"><link rel="icon" href="/static/icons/icon-192.png">
<meta name="theme-color" content="#f5f6fa" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0b0e14" media="(prefers-color-scheme: dark)">
<style>
  :root { --bg:#f5f6fa; --surface:#fff; --border:#e4e7ee; --text:#0f172a; --text-2:#64748b;
          --accent:#2563eb; --danger:#dc2626; color-scheme: light; }
  @media (prefers-color-scheme: dark) { :root { --bg:#0b0e14; --surface:#12161f; --border:#232a37;
          --text:#e6e9ef; --text-2:#a7b0c0; --accent:#4f8bff; --danger:#f87171; color-scheme: dark; } }
  * { box-sizing: border-box; margin: 0; }
  body { min-height: 100vh; display: grid; place-items: center; padding: 24px;
         background: var(--bg); color: var(--text);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei UI", sans-serif; }
  form { width: min(380px, 100%); background: var(--surface); border: 1px solid var(--border);
         border-radius: 18px; padding: 28px; box-shadow: 0 8px 30px rgba(15,23,42,.08); }
  img { width: 44px; height: 44px; border-radius: 11px; display: block; }
  h1 { font-size: 1.25rem; margin: 16px 0 4px; }
  p { color: var(--text-2); font-size: .88rem; line-height: 1.6; }
  input { width: 100%; height: 46px; margin: 18px 0 10px; padding: 0 14px; font: inherit; font-size: .95rem;
          color: var(--text); background: transparent; border: 1px solid var(--border); border-radius: 12px; outline: none; }
  input:focus { border-color: var(--accent); }
  button { width: 100%; height: 46px; border: 0; border-radius: 12px; background: var(--accent); color: #fff;
           font: inherit; font-weight: 600; cursor: pointer; }
  .err { color: var(--danger); font-size: .85rem; margin-bottom: 8px; }
</style></head>
<body><form method="post" action="/login">
  <img src="/static/icons/icon-192.png" alt="">
  <h1>BiliSpeed</h1>
  <p>输入访问令牌。令牌在电脑上 BiliSpeed 文件夹的 .env 文件里（BILISPEED_ACCESS_TOKEN）。</p>
  <input type="password" name="token" placeholder="访问令牌" autocomplete="current-password" autofocus required>
  __ERROR__
  <input type="hidden" name="next" value="__NEXT__">
  <button type="submit">登录</button>
</form></body></html>"""


def _login_page(next_url: str, error: str = "") -> HTMLResponse:
    html = _LOGIN_PAGE.replace("__NEXT__", html_escape(_safe_next(next_url)))
    html = html.replace("__ERROR__", f'<div class="err">{html_escape(error)}</div>' if error else "")
    return HTMLResponse(html, status_code=401 if error else 200)


@app.get("/login")
async def login_form(next: str = "/"):
    return _login_page(next)


@app.post("/login")
async def login_submit(request: Request):
    form = urllib.parse.parse_qs((await request.body()).decode("utf-8", "replace"))
    token = (form.get("token") or [""])[0].strip()
    next_url = _safe_next((form.get("next") or ["/"])[0])
    if not ACCESS_TOKEN or not hmac.compare_digest(token, ACCESS_TOKEN):
        key, now = _client_key(request), time.time()
        recent = [t for t in _login_fails.get(key, []) if now - t < _LOGIN_WINDOW]
        recent.append(now)
        _login_fails[key] = recent
        await asyncio.sleep(1)  # slow down guessing
        if len(recent) > _LOGIN_MAX_FAILS:
            resp = _login_page(next_url, "尝试次数过多，请 15 分钟后再试")
            resp.status_code = 429
            return resp
        return _login_page(next_url, "令牌不正确")
    resp = RedirectResponse(next_url, status_code=303)
    resp.set_cookie(
        _AUTH_COOKIE, _cookie_value(), max_age=365 * 86400, httponly=True, samesite="lax",
        secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https",
    )
    return resp


class SummarizeRequest(BaseModel):
    url: str
    force: bool = False  # bypass cache and regenerate


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")

@app.get("/notes")
async def serve_notes():
    return FileResponse("static/notes.html")


# PWA: the service worker must be served from the root to control every page,
# and must not be HTTP-cached or updates would be delayed.
@app.get("/sw.js")
async def serve_sw():
    return FileResponse("static/sw.js", media_type="application/javascript",
                        headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest")
async def serve_manifest():
    return FileResponse("static/manifest.webmanifest", media_type="application/manifest+json")


@app.get("/favicon.ico")
async def serve_favicon():
    return FileResponse("static/icons/favicon.ico", media_type="image/x-icon")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _session_public(sid: str, s: dict) -> dict:
    """Session fields the frontend needs (no transcript — fetched on demand)."""
    return {
        "session_id": sid,
        "title": s.get("title", ""),
        "url": s.get("url", ""),
        "platform": s.get("platform"),
        "summary": s.get("summary", ""),
        "messages": [m for m in s.get("messages", []) if m.get("role") in ("user", "assistant")],
        "created_at": s.get("created_at", 0),
    }


def _find_cached(video_key: str | None) -> str | None:
    if not video_key:
        return None
    for item in _list_sessions():
        if item.get("video_key") == video_key:
            return item["id"]
    return None


# ---------------------------------------------------------------------------
# Long transcripts: compaction, chunking, retrieval
# ---------------------------------------------------------------------------

_TS_LINE_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]\s*(.*)$")


def _compact_transcript(text: str, block_sec: int = 30) -> str:
    """Merge short timestamped lines into ~block_sec blocks with one timestamp each.

    Whisper/subtitle lines are often 1–3 s long, so the "[HH:MM:SS] " prefixes alone
    can be a third of the prompt. Untimestamped text is returned unchanged.
    """
    blocks: list[tuple[int, list[str]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _TS_LINE_RE.match(line)
        if not m:
            if blocks:
                blocks[-1][1].append(line)
            else:
                blocks.append((-1, [line]))
            continue
        secs = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if not blocks or blocks[-1][0] < 0 or secs - blocks[-1][0] >= block_sec:
            blocks.append((secs, []))
        if m.group(4):
            blocks[-1][1].append(m.group(4))
    if not blocks or all(start < 0 for start, _ in blocks):
        return text
    return "\n".join(
        (f"[{_fmt_ts(start)}] " if start >= 0 else "") + " ".join(parts)
        for start, parts in blocks if parts
    )


def _split_by_chars(text: str, max_chars: int) -> list[str]:
    """Split on line boundaries into pieces of at most ~max_chars."""
    parts, cur, size = [], [], 0
    lines = []
    for line in text.splitlines():
        # A single huge line (e.g. untimestamped text) must not produce an oversized part
        lines += [line[i:i + max_chars] for i in range(0, len(line), max_chars)] or [""]
    for line in lines:
        if cur and size + len(line) + 1 > max_chars:
            parts.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        parts.append("\n".join(cur))
    return parts


def _bigrams(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _relevant_excerpt(compact: str, query: str, budget: int) -> str:
    """Pick the transcript blocks sharing the most character bigrams with the query
    (works for Chinese without a tokenizer), kept in chronological order."""
    lines = compact.splitlines()
    q = _bigrams(query)
    scored = sorted(
        range(len(lines)),
        key=lambda i: len(q & _bigrams(lines[i])),
        reverse=True,
    )
    chosen, size = set(), 0
    for i in scored:
        # Take each hit with its neighbours for context
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(lines) and j not in chosen and size + len(lines[j]) <= budget:
                chosen.add(j)
                size += len(lines[j]) + 1
        if size >= budget:
            break
    return "\n".join(lines[i] for i in sorted(chosen))


def _chat_system_prompt(session: dict, question: str = "") -> str:
    label = _PLATFORM_LABEL.get(session.get("platform"), "")
    compact = _compact_transcript(session.get("subtitles", ""))
    if len(compact) <= LLM_MAX_INPUT_CHARS:
        transcript_title, transcript = "原始文字稿", compact
    else:
        transcript_title = "文字稿节选（视频较长，以下是与当前问题最相关的片段）"
        transcript = _relevant_excerpt(compact, question, LLM_MAX_INPUT_CHARS * 2 // 3)
    return (
        f"你是一个视频内容问答助手。以下是{label}视频《{session.get('title', '')}》的文字稿和总结。\n\n"
        f"【回答规则】\n"
        f"- 用户问什么就答什么，不要拒绝或回避\n"
        f"- 如果用户要求查看原文、文稿、字幕，直接输出下方文字稿的相关内容\n"
        f"- 回答必须详尽，尽量引用文字稿中的原话、数字、例子，不要只给一两句总结\n"
        f"- 引用文字稿内容时，附上对应时间戳，格式 [HH:MM:SS]\n"
        f"- 当问题稍微超出视频内容时，结合已有知识补充，并注明（视频未直接提及）\n"
        f"- 只有当问题完全与视频无关时，才说明无法回答\n\n"
        f"【视频总结】\n{session.get('summary', '')}\n\n"
        f"【{transcript_title}】\n{transcript}"
    )


async def _summarize_events(url: str, force: bool = False):
    """Full pipeline as event dicts: step / meta / token / error / done(+cached)."""
    loop = asyncio.get_running_loop()

    # ── Step 0: cache hit by URL (no network needed) ──────────────────
    if not force:
        cached = _find_cached(_video_key(url))
        if cached and (s := _get_session(cached)):
            yield {"cached": True, "done": True, **_session_public(cached, s)}
            return

    # ── Step 1: subtitle extraction ───────────────────────────────────
    yield {"step": "🔍 检测字幕中..."}
    try:
        meta, subtitle_text = await loop.run_in_executor(
            None, _extract_subtitles_sync, url
        )
    except Exception as e:
        yield {"error": f"提取失败: {str(e)}"}
        return
    title = meta["title"]
    yield {"meta": meta}

    # Short links (b23.tv) only resolve to a cache key after extraction
    video_key = _video_key(meta["url"]) or _video_key(url)
    if not force:
        cached = _find_cached(video_key)
        if cached and (s := _get_session(cached)):
            yield {"cached": True, "done": True, **_session_public(cached, s)}
            return

    # A transcript from an earlier (possibly failed/interrupted) run beats re-transcribing
    if not subtitle_text.strip():
        subtitle_text = _load_transcript(video_key)
        if subtitle_text.strip():
            yield {"step": "📄 使用已缓存的文字稿（跳过语音转录）..."}

    # ── Step 2: ASR (only when no subtitles found) ────────────────────
    tmpdir_obj = None
    if not subtitle_text.strip():
        yield {"step": "📥 无字幕，下载音频中（使用最低码率）..."}
        try:
            tmpdir_obj = tempfile.TemporaryDirectory()
            audio_path = await loop.run_in_executor(
                None, _download_audio_sync, url, tmpdir_obj.name
            )
            if not audio_path:
                yield {"error": "无法下载音频，请检查视频链接是否有效。"}
                return

            size_mb = os.path.getsize(audio_path) / (1024 * 1024)
            use_local = ASR_BACKEND == "local" or (
                ASR_BACKEND == "auto" and await loop.run_in_executor(None, _local_asr_available)
            )
            local_ok = False
            if use_local:
                yield {"step": f"🎙️ 本地 GPU 语音转录中（{size_mb:.0f} MB）..."}
                progress: asyncio.Queue = asyncio.Queue()
                fut = loop.run_in_executor(
                    None, _local_transcribe_sync, audio_path,
                    lambda done, total: loop.call_soon_threadsafe(progress.put_nowait, (done, total)),
                )
                # Relay progress until the transcription finishes
                while not fut.done():
                    getter = asyncio.ensure_future(progress.get())
                    await asyncio.wait({fut, getter}, return_when=asyncio.FIRST_COMPLETED)
                    if getter.done():
                        done, total = getter.result()
                        if total:
                            yield {"step": f"🎙️ 本地 GPU 语音转录中 {done}/{total} 段（{done * 100 // total}%）..."}
                    else:
                        getter.cancel()
                await asyncio.sleep(0)  # let call_soon_threadsafe callbacks land
                last = None
                while not progress.empty():
                    last = progress.get_nowait()
                if last and last[1]:
                    yield {"step": f"🎙️ 本地 GPU 语音转录中 {last[0]}/{last[1]} 段（{last[0] * 100 // last[1]}%）..."}
                try:
                    subtitle_text = fut.result()
                    local_ok = True
                except Exception as e:
                    if ASR_BACKEND == "local":
                        raise
                    print(f"[warn] local ASR failed, falling back to OpenAI: {e}")
                    yield {"step": "⚠️ 本地转写失败，改用 OpenAI Whisper..."}
            if not local_ok:
                yield {"step": f"🎙️ OpenAI 语音转录中（{size_mb:.0f} MB）..."}
                subtitle_text = await loop.run_in_executor(
                    None, _whisper_transcribe_sync, audio_path
                )
        except Exception as e:
            yield {"error": f"音频处理失败: {str(e)}"}
            return
        finally:
            if tmpdir_obj:
                tmpdir_obj.cleanup()

    if not subtitle_text.strip():
        yield {"error": "未能获取视频内容，该视频可能受地区或登录限制。"}
        return
    _save_transcript(video_key, subtitle_text)

    # ── Step 3: LLM summarize ─────────────────────────────────────────
    label = _PLATFORM_LABEL.get(meta.get("platform"), "")
    compact = _compact_transcript(subtitle_text)
    system_msg = "你是一个专业的视频内容总结助手。你的任务是写详细、完整的视频笔记，不允许省略细节，不允许用简短条目替代段落。"
    note_rules = (
        f"请用中文写一份**深度详细**的视频笔记，使用 Markdown 格式，要求如下：\n"
        f"1. 开头用 2-3 句话概括核心主题\n"
        f"2. 按视频实际叙述顺序，为每个独立话题写一个 ## 小节\n"
        f"3. **每个 ## 小节标题后面必须紧跟该话题开始的时间戳**，格式：`## 话题标题 [HH:MM:SS]`\n"
        f"4. **每个小节必须用完整段落展开，不少于 3-5 句话**，保留视频中的具体细节：数字、例子、类比、引用原话\n"
        f"5. 当段落中提到某个关键细节时，可在句末附上对应时间戳，如：（见 [00:12:34]）\n"
        f"6. 禁止用一句话条目草草带过——宁可多写，不可省略\n"
        f"7. 整体字数不少于 600 字"
    )

    if len(compact) <= LLM_MAX_INPUT_CHARS:
        yield {"step": "✨ AI 生成总结中..."}
        summary_prompt = (
            f"以下是{label}视频《{title}》的完整文字稿（由字幕或语音转录获得）。\n"
            f"文字稿中每行开头的 [HH:MM:SS] 是视频时间戳。\n\n"
            f"文字稿：\n{compact}\n\n{note_rules}"
        )
    else:
        # Too long for one request: take notes on each part concurrently, then merge
        pieces = _split_by_chars(compact, LLM_MAX_INPUT_CHARS)
        n = len(pieces)
        yield {"step": f"✨ 视频较长，分 {n} 部分并行总结中（0/{n}）..."}
        sem = asyncio.Semaphore(4)

        async def part_notes(i: int, piece: str) -> tuple[int, str]:
            async with sem:
                resp = await async_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": (
                            f"以下是{label}视频《{title}》文字稿的第 {i + 1}/{n} 部分。"
                            f"每行开头的 [HH:MM:SS] 是视频时间戳。\n\n{piece}\n\n"
                            f"请为这一部分写详细笔记：按叙述顺序分成若干 ## 小节，"
                            f"标题格式 `## 话题标题 [HH:MM:SS]`，每节用完整段落保留具体细节、数字、例子和原话。"
                        )},
                    ],
                    temperature=0.3,
                )
                return i, resp.choices[0].message.content or ""

        notes = [""] * n
        try:
            for k, coro in enumerate(asyncio.as_completed([part_notes(i, p) for i, p in enumerate(pieces)]), 1):
                i, text = await coro
                notes[i] = text
                yield {"step": f"✨ 视频较长，分 {n} 部分并行总结中（{k}/{n}）..."}
        except Exception as e:
            yield {"error": f"LLM调用失败: {str(e)}"}
            return
        yield {"step": "✨ 整合各部分笔记中..."}
        joined = "\n\n".join(f"### 第 {i + 1} 部分笔记\n{t}" for i, t in enumerate(notes))
        summary_prompt = (
            f"以下是{label}视频《{title}》按时间顺序分段写的笔记（视频很长，分 {n} 部分处理）。\n\n"
            f"{joined}\n\n"
            f"请把它们整合成一份完整、连贯的视频笔记：去掉重复，合并跨段延续的话题，"
            f"保留所有重要细节和时间戳，不要大幅压缩。\n{note_rules}"
        )

    summary_parts: list[str] = []
    try:
        stream = await async_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": summary_prompt},
            ],
            temperature=0.3,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if delta:
                summary_parts.append(delta)
                yield {"token": delta}
        summary = "".join(summary_parts)
    except Exception as e:
        yield {"error": f"LLM调用失败: {str(e)}"}
        return

    # ── Step 4: create + persist session ──────────────────────────────
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "id": session_id,
        "title": title,
        "url": meta["url"],
        "platform": meta.get("platform"),
        "video_key": video_key,
        "summary": summary,
        "subtitles": subtitle_text,
        "messages": [],
        "created_at": int(time.time()),
    }
    try:
        _save_session(session_id)
    except OSError as e:
        print(f"[warn] failed to persist session {session_id}: {e}")
    yield {"done": True, **_session_public(session_id, sessions[session_id])}


@app.post("/api/summarize")
async def api_summarize(request: SummarizeRequest):
    async def gen():
        async for event in _summarize_events(request.url, request.force):
            yield _sse(event)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Background jobs: several videos processed in parallel, independent of the page.
# In-memory only — finished results live on as sessions; the queue itself
# does not survive a restart.
# ---------------------------------------------------------------------------

MAX_PARALLEL_JOBS = max(1, int(os.getenv("MAX_PARALLEL_JOBS", "3")))
_ACTIVE = ("queued", "running")

jobs: dict[str, dict] = {}
_job_tasks: dict[str, asyncio.Task] = {}
_job_semaphore: asyncio.Semaphore | None = None


def _semaphore() -> asyncio.Semaphore:
    # Created lazily so it binds to the running event loop
    global _job_semaphore
    if _job_semaphore is None:
        _job_semaphore = asyncio.Semaphore(MAX_PARALLEL_JOBS)
    return _job_semaphore


class JobsRequest(BaseModel):
    urls: list[str] = []
    text: str = ""      # raw shared text, e.g. "【标题】 https://b23.tv/xxx" from an iOS Shortcut
    force: bool = False


_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>，。】]+")


def _job_public(job: dict) -> dict:
    return {k: v for k, v in job.items() if k != "force"}


async def _run_job(job_id: str) -> None:
    job = jobs[job_id]
    try:
        async with _semaphore():
            if job["status"] != "queued":
                return
            job["status"] = "running"
            job["step"] = "开始处理..."
            async for event in _summarize_events(job["url"], job["force"]):
                if "step" in event:
                    job["step"] = event["step"]
                elif "meta" in event:
                    job["title"] = event["meta"].get("title") or job["title"]
                elif "token" in event:
                    job["chars"] += len(event["token"])
                    job["step"] = "✨ AI 生成总结中..."
                elif "error" in event:
                    job.update(status="error", error=event["error"], step="")
                    return
                elif event.get("done"):
                    job.update(
                        status="done", step="", session_id=event["session_id"],
                        title=event.get("title") or job["title"], cached=bool(event.get("cached")),
                    )
                    return
            job.update(status="error", error="处理意外中断。", step="")
    except asyncio.CancelledError:
        job.update(status="cancelled", step="")
    except Exception as e:  # never let a job die silently
        job.update(status="error", error=f"内部错误: {e}", step="")
    finally:
        job["finished_at"] = int(time.time())
        _job_tasks.pop(job_id, None)


def _enqueue(url: str, force: bool) -> dict:
    key = _video_key(url)
    # Same video already in flight → reuse that job instead of paying twice
    for job in jobs.values():
        if job["status"] in _ACTIVE and (job["url"] == url or (key and job["video_key"] == key)):
            return job
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id, "url": url, "video_key": key, "force": force,
        "status": "queued", "step": "排队中...", "title": "", "chars": 0,
        "session_id": None, "error": None, "cached": False,
        "created_at": int(time.time()), "finished_at": None,
    }
    jobs[job_id] = job
    _job_tasks[job_id] = asyncio.create_task(_run_job(job_id))
    return job


@app.post("/api/jobs")
async def api_create_jobs(request: JobsRequest):
    candidates = [u.strip() for u in request.urls if u.strip()]
    candidates += _URL_IN_TEXT_RE.findall(request.text or "")
    urls = list(dict.fromkeys(candidates))
    if not urls:
        raise HTTPException(status_code=422, detail="没有找到有效的链接。")
    if len(urls) > 50:
        raise HTTPException(status_code=422, detail="一次最多 50 个链接。")
    created = [_job_public(_enqueue(u, request.force)) for u in urls]
    return {"items": created, "max_parallel": MAX_PARALLEL_JOBS}


@app.get("/api/jobs")
async def api_list_jobs():
    items = sorted(jobs.values(), key=lambda j: j["created_at"], reverse=True)
    return {"items": [_job_public(j) for j in items], "max_parallel": MAX_PARALLEL_JOBS}


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str):
    """Cancel an active job, or remove a finished one from the list."""
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在。")
    if job["status"] in _ACTIVE:
        task = _job_tasks.get(job_id)
        if task:
            task.cancel()
        job.update(status="cancelled", step="")
    else:
        jobs.pop(job_id, None)
    return {"ok": True}


@app.delete("/api/jobs")
async def api_clear_jobs():
    """Remove every finished job (done / error / cancelled) from the list."""
    for jid in [j for j, job in jobs.items() if job["status"] not in _ACTIVE]:
        jobs.pop(jid, None)
    return {"ok": True}


@app.get("/api/history")
async def api_history():
    return {"items": _list_sessions()}


@app.get("/api/session/{session_id}")
async def api_session(session_id: str):
    session = _get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")
    return _session_public(session_id, session)


@app.delete("/api/session/{session_id}")
async def api_delete_session(session_id: str):
    if not _get_session(session_id):
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")
    sessions.pop(session_id, None)
    try:
        os.remove(_session_path(session_id))
    except OSError:
        pass
    return {"ok": True}


@app.get("/api/transcript/{session_id}")
async def api_transcript(session_id: str):
    session = _get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")
    return {"title": session["title"], "transcript": session["subtitles"]}


@app.post("/api/chat")
async def api_chat(request: ChatRequest):
    session = _get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")

    history = [m for m in session.get("messages", []) if m.get("role") in ("user", "assistant")]
    messages = (
        [{"role": "system", "content": _chat_system_prompt(session, request.message)}]
        + history
        + [{"role": "user", "content": request.message}]
    )

    async def gen():
        parts: list[str] = []
        try:
            stream = await async_client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=0.5,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    parts.append(delta)
                    yield _sse({"token": delta})
        except Exception as e:
            # Nothing is stored on failure, so the session stays consistent
            yield _sse({"error": f"LLM调用失败: {str(e)}"})
            return

        reply = "".join(parts)
        session.setdefault("messages", []).extend([
            {"role": "user", "content": request.message},
            {"role": "assistant", "content": reply},
        ])
        try:
            _save_session(request.session_id)
        except OSError as e:
            print(f"[warn] failed to persist session {request.session_id}: {e}")
        yield _sse({"done": True, "response": reply})

    return StreamingResponse(gen(), media_type="text/event-stream")


# Mount static files after route definitions
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    # Loopback only: remote access goes through Tailscale serve/funnel, which proxy to
    # 127.0.0.1. Binding 0.0.0.0 would also expose the app to everyone on the LAN.
    uvicorn.run(app, host=os.getenv("BILISPEED_HOST", "127.0.0.1"), port=int(os.getenv("BILISPEED_PORT", "8000")))
