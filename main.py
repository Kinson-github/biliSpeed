import os
import re
import uuid
import asyncio
import tempfile
import json
import math
import shutil
import subprocess
import urllib.request
import functools

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI, AsyncOpenAI
import yt_dlp

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
async_client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

# ---------------------------------------------------------------------------
# In-memory session store
# shape: { session_id: { title, summary, subtitles, messages: [...] } }
# ---------------------------------------------------------------------------
sessions: dict[str, dict] = {}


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

    # Put the video's own language first, then fall back to common languages
    video_lang = (info.get("language") or "").lower()
    if video_lang.startswith("zh"):
        preferred = ["zh-CN", "zh-Hans", "zh", "ai-zh", "en"]
    elif video_lang.startswith("en"):
        preferred = ["en", "zh-CN", "zh-Hans", "zh", "ai-zh"]
    else:
        # Unknown language: prefer matching code, then zh, then en
        preferred = [video_lang, "zh-CN", "zh-Hans", "zh", "ai-zh", "en"]
    print(f"[info] video language={video_lang!r}, subtitle preference={preferred[:3]}")

    for source_key in ["requested_subtitles", "subtitles", "automatic_captions"]:
        source = info.get(source_key) or {}
        if not source:
            continue

        # Build ordered list: preferred langs first, then everything else
        all_available = list(source.keys())
        langs_to_try = [l for l in preferred if l in all_available]
        langs_to_try += [l for l in all_available if l not in langs_to_try]

        for lang in langs_to_try:
            entries = source[lang]
            if isinstance(entries, dict):
                entries = [entries]
            if not isinstance(entries, list):
                continue

            def fmt_priority(e):
                return {"json3": 0, "srt": 1, "vtt": 2, "json": 3}.get(
                    e.get("ext", ""), 9
                )

            for entry in sorted(entries, key=fmt_priority):
                # In-memory data (Bilibili extractor often stores inline)
                raw = entry.get("data") or ""
                if raw and raw.strip():
                    text = _decode_subtitle(raw, entry.get("ext", ""))
                    if text.strip():
                        print(f"[info] subtitle from in-memory data ({lang}, {entry.get('ext')})")
                        return text

                sub_url = entry.get("url", "")
                if not sub_url:
                    continue
                try:
                    req = urllib.request.Request(sub_url, headers=headers)
                    with urllib.request.urlopen(req, timeout=20) as r:
                        raw = r.read().decode("utf-8", errors="ignore")
                    text = _decode_subtitle(raw, entry.get("ext", ""))
                    if text.strip():
                        print(f"[info] subtitle via URL ({lang}, {entry.get('ext')})")
                        return text
                except Exception as e:
                    print(f"[warn] subtitle URL failed ({lang}): {e}")
                    continue
    return ""


# ---------------------------------------------------------------------------
# Subtitle extraction
# ---------------------------------------------------------------------------

def _extract_subtitles_sync(url: str):
    """Blocking subtitle extraction; run via executor."""
    # ── Step 1: extract info (no file writing) ────────────────────────────
    ydl_opts = {
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        title = info.get("title", "未知标题")

    # ── Debug: show every subtitle source yt-dlp found ───────────────────
    for source_key in ["subtitles", "automatic_captions", "requested_subtitles"]:
        source = info.get(source_key) or {}
        if not source:
            print(f"[debug] {source_key}: (none)")
            continue
        print(f"[debug] {source_key} langs available: {list(source.keys())}")
        for lang, entries in source.items():
            if isinstance(entries, dict):
                entries = [entries]
            if isinstance(entries, list):
                for e in entries:
                    has_data = bool((e.get("data") or "").strip())
                    print(
                        f"[debug]   {lang}: ext={e.get('ext','?')}  "
                        f"data={'yes' if has_data else 'no'}  "
                        f"url={'yes' if e.get('url') else 'no'}"
                    )

    # ── Step 2: try to get subtitle text from the info dict ───────────────
    subtitle_text = _extract_from_info_dict(info)
    if subtitle_text.strip():
        return title, subtitle_text

    # ── Step 3: fallback — let yt-dlp write files (needs no ffmpeg) ───────
    print("[info] info-dict extraction empty, trying file-based fallback...")
    with tempfile.TemporaryDirectory() as tmpdir:
        outtmpl = os.path.join(tmpdir, "video.%(ext)s")
        ydl_opts2 = {
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["all"],   # grab every available language
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts2) as ydl:
            ydl.download([url])

        all_files = os.listdir(tmpdir)
        print(f"[info] yt-dlp wrote {len(all_files)} file(s): {all_files}")

        candidates = []
        for fname in all_files:
            lower = fname.lower()
            if any(lower.endswith(ext) for ext in (".srt", ".vtt", ".json3", ".json")):
                candidates.append(os.path.join(tmpdir, fname))

        if candidates:
            def sort_key(p):
                for i, ext in enumerate([".srt", ".vtt", ".json3", ".json"]):
                    if p.lower().endswith(ext):
                        return i
                return 99

            candidates.sort(key=sort_key)
            subtitle_text = _parse_subtitle_file(candidates[0])
            if subtitle_text.strip():
                print(f"[info] parsed subtitle from file: {os.path.basename(candidates[0])}")
                return title, subtitle_text

    return title, ""


def _download_audio_sync(url: str, tmpdir: str) -> str:
    """Download lowest-quality audio to tmpdir. Returns file path or ''."""
    ydl_opts = {
        # worstaudio = smallest file; speech recognition doesn't need quality
        "format": "worstaudio[ext=m4a]/worstaudio[ext=webm]/worstaudio/worst",
        "outtmpl": os.path.join(tmpdir, "audio.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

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
            model="whisper-1",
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

    # File too large — split into chunks
    num_chunks = math.ceil(size_mb / 24)
    duration = _get_audio_duration(audio_path)
    chunk_duration = duration / num_chunks
    print(f"[info] Whisper: 文件过大，分 {num_chunks} 段转录（每段约 {chunk_duration/60:.1f} 分钟）")

    ext = os.path.splitext(audio_path)[1]
    tmpdir = os.path.dirname(audio_path)
    parts: list[str] = []

    ffmpeg, _ = _find_ffmpeg()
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
        chunk_mb = os.path.getsize(chunk_path) / (1024 * 1024)
        print(f"[info] Whisper: 转录第 {i+1}/{num_chunks} 段 ({chunk_mb:.1f} MB)...")
        parts.append(_whisper_transcribe_file(chunk_path, time_offset=start))

    text = "\n".join(parts)
    print(f"[whisper] 转录完成，共 {len(text)} 字符，前300字：\n{text[:300]}\n---")
    return text


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="BiliSpeed – Bilibili Video Summarizer")


class SummarizeRequest(BaseModel):
    url: str


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")

@app.get("/notes")
async def serve_notes():
    return FileResponse("static/notes.html")


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/summarize")
async def api_summarize(request: SummarizeRequest):
    loop = asyncio.get_event_loop()

    async def gen():
        # ── Step 1: subtitle extraction ───────────────────────────────────
        yield _sse({"step": "🔍 检测字幕中..."})
        try:
            title, subtitle_text = await loop.run_in_executor(
                None, _extract_subtitles_sync, request.url
            )
        except Exception as e:
            yield _sse({"error": f"提取失败: {str(e)}"})
            return

        # ── Step 2: Whisper ASR (only when no subtitles found) ────────────
        tmpdir_obj = None
        if not subtitle_text.strip():
            yield _sse({"step": "📥 无字幕，下载音频中（使用最低码率）..."})
            try:
                tmpdir_obj = tempfile.TemporaryDirectory()
                audio_path = await loop.run_in_executor(
                    None, _download_audio_sync, request.url, tmpdir_obj.name
                )
                if not audio_path:
                    yield _sse({"error": "无法下载音频，请检查视频链接是否有效。"})
                    return

                size_mb = os.path.getsize(audio_path) / (1024 * 1024)
                est_sec = max(20, int(size_mb * 4))
                yield _sse({"step": f"🎙️ AI 语音转录中（{size_mb:.0f} MB，预计 {est_sec} 秒）..."})

                subtitle_text = await loop.run_in_executor(
                    None, _whisper_transcribe_sync, audio_path
                )
            except Exception as e:
                yield _sse({"error": f"音频处理失败: {str(e)}"})
                return
            finally:
                if tmpdir_obj:
                    tmpdir_obj.cleanup()

        if not subtitle_text.strip():
            yield _sse({"error": "未能获取视频内容，该视频可能受地区或登录限制。"})
            return

        # ── Step 3: LLM summarize ─────────────────────────────────────────
        yield _sse({"step": "✨ AI 生成总结中..."})
        summary_prompt = (
            f"以下是B站视频《{title}》的完整文字稿（由字幕或语音转录获得）。\n"
            f"文字稿中每行开头的 [HH:MM:SS] 是视频时间戳。\n\n"
            f"文字稿：\n{subtitle_text}\n\n"
            f"请用中文写一份**深度详细**的视频笔记，使用 Markdown 格式，要求如下：\n"
            f"1. 开头用 2-3 句话概括核心主题\n"
            f"2. 按视频实际叙述顺序，为每个独立话题写一个 ## 小节\n"
            f"3. **每个 ## 小节标题后面必须紧跟该话题在文字稿中开始的时间戳**，格式：`## 话题标题 [HH:MM:SS]`\n"
            f"4. **每个小节必须用完整段落展开，不少于 3-5 句话**，保留视频中的具体细节：数字、例子、类比、引用原话\n"
            f"5. 当段落中提到某个关键细节时，可在句末附上对应时间戳，如：（见 [00:12:34]）\n"
            f"6. 禁止用一句话条目草草带过——宁可多写，不可省略\n"
            f"7. 整体字数不少于 600 字"
        )
        summary_parts: list[str] = []
        try:
            stream = await async_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的视频内容总结助手。你的任务是写详细、完整的视频笔记，不允许省略细节，不允许用简短条目替代段落。"},
                    {"role": "user", "content": summary_prompt},
                ],
                temperature=0.3,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    summary_parts.append(delta)
                    yield _sse({"token": delta})
            summary = "".join(summary_parts)
        except Exception as e:
            yield _sse({"error": f"LLM调用失败: {str(e)}"})
            return

        # ── Step 4: create session, return result ─────────────────────────
        session_id = str(uuid.uuid4())
        system_prompt = (
            f"你是一个视频内容问答助手。以下是B站视频《{title}》的文字稿和总结。\n\n"
            f"【回答规则】\n"
            f"- 用户问什么就答什么，不要拒绝或回避\n"
            f"- 如果用户要求查看原文、文稿、字幕，直接把下方「原始文字稿」完整输出\n"
            f"- 回答必须详尽，尽量引用文字稿中的原话、数字、例子，不要只给一两句总结\n"
            f"- 每次回答字数不少于 150 字，涉及具体知识点时不少于 300 字\n"
            f"- 当问题稍微超出视频内容时，结合已有知识补充，并注明（视频未直接提及）\n"
            f"- 只有当问题完全与视频无关时，才说明无法回答\n\n"
            f"【视频总结】\n{summary}\n\n"
            f"【原始文字稿】\n{subtitle_text}"
        )
        sessions[session_id] = {
            "title": title,
            "summary": summary,
            "subtitles": subtitle_text,
            "messages": [{"role": "system", "content": system_prompt}],
        }
        yield _sse({"done": True, "session_id": session_id, "title": title, "summary": summary})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/transcript/{session_id}")
async def api_transcript(session_id: str):
    session = sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")
    return {"title": session["title"], "transcript": session["subtitles"]}


@app.post("/api/chat")
async def api_chat(request: ChatRequest):
    session = sessions.get(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在或已过期。")

    session["messages"].append({"role": "user", "content": request.message})

    try:
        resp = await async_client.chat.completions.create(
            model=LLM_MODEL,
            messages=session["messages"],
            temperature=0.5,
        )
        reply = resp.choices[0].message.content
    except Exception as e:
        # Remove the user message we just appended so state stays consistent
        session["messages"].pop()
        raise HTTPException(status_code=500, detail=f"LLM调用失败: {str(e)}")

    session["messages"].append({"role": "assistant", "content": reply})
    return {"response": reply}


# Mount static files after route definitions
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
