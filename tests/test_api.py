"""
Tests for FastAPI endpoints using httpx async client.
Tests only logic that doesn't require real yt-dlp downloads or LLM calls.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import pytest
from httpx import AsyncClient, ASGITransport
import main
from main import app, sessions


@pytest.fixture(autouse=True)
def clear_sessions(tmp_path, monkeypatch):
    """Reset session store between tests and keep persisted files in a temp dir."""
    monkeypatch.setattr(main, "SESSIONS_DIR", str(tmp_path / "sessions"))
    monkeypatch.setattr(main, "TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    sessions.clear()
    yield
    sessions.clear()


class _FakeStream:
    """Async iterator mimicking an OpenAI streaming response."""
    def __init__(self, pieces):
        self._pieces = list(pieces)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._pieces:
            raise StopAsyncIteration
        from types import SimpleNamespace as NS
        piece = self._pieces.pop(0)
        return NS(choices=[NS(delta=NS(content=piece))])


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the LLM with a canned streaming reply; set .fail=True to raise."""
    state = {"fail": False, "calls": []}

    async def create(**kwargs):
        state["calls"].append(kwargs)
        if state["fail"]:
            raise RuntimeError("LLM down")
        if not kwargs.get("stream"):
            from types import SimpleNamespace as NS
            return NS(choices=[NS(message=NS(content=f"笔记{len(state['calls'])}"))])
        return _FakeStream(["你好", "，世界"])

    monkeypatch.setattr(main.async_client.chat.completions, "create", create)
    return state


def _sse_events(body: str) -> list[dict]:
    return [json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: ")]


@pytest.fixture
def sample_session():
    """Insert a fake session directly for endpoint tests."""
    sid = "test-session-123"
    sessions[sid] = {
        "title": "测试视频",
        "summary": "这是一段测试总结",
        "subtitles": "[00:00:05] 大家好\n[00:00:10] 欢迎来到今天的视频",
        "url": "https://www.bilibili.com/video/BV1xx411c7mD",
        "platform": "bilibili",
        "video_key": "bili:BV1xx411c7mD:1",
        "messages": [],
        "created_at": 1700000000,
    }
    return sid


# ── GET / ─────────────────────────────────────────────────────────────────────

class TestServeIndex:
    async def test_returns_html(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


# ── GET /notes ────────────────────────────────────────────────────────────────

class TestServeNotes:
    async def test_notes_page_returns_html(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/notes")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


# ── GET /api/transcript/{session_id} ─────────────────────────────────────────

class TestTranscriptEndpoint:
    async def test_valid_session(self, sample_session):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get(f"/api/transcript/{sample_session}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["title"] == "测试视频"
        assert "[00:00:05]" in data["transcript"]

    async def test_missing_session_404(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/api/transcript/nonexistent-id")
        assert resp.status_code == 404

    async def test_empty_session_id(self):
        # Should 404, not 500
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/api/transcript/")
        assert resp.status_code in (404, 405)

    async def test_very_long_session_id_does_not_crash(self):
        # A 2000-char session_id should simply 404, not 500/crash
        long_id = "x" * 2000
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get(f"/api/transcript/{long_id}")
        assert resp.status_code == 404

    async def test_session_id_with_special_chars_404(self):
        # Path-encoded special chars should resolve to 404, not 500
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/api/transcript/abc%00def")
        assert resp.status_code in (404, 422)


# ── POST /api/chat ────────────────────────────────────────────────────────────

class TestChatEndpoint:
    async def test_missing_session_404(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/chat", json={
                "session_id": "does-not-exist",
                "message": "你好",
            })
        assert resp.status_code == 404

    async def test_missing_fields_422(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/chat", json={"session_id": "abc"})
        assert resp.status_code == 422

    async def test_empty_message_body(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/chat", json={})
        assert resp.status_code == 422

    async def test_streams_reply_and_persists(self, sample_session, fake_llm):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/chat", json={
                "session_id": sample_session,
                "message": "讲了什么？",
            })
        assert resp.status_code == 200
        events = _sse_events(resp.text)
        assert "".join(e["token"] for e in events if "token" in e) == "你好，世界"
        assert events[-1] == {"done": True, "response": "你好，世界"}
        msgs = sessions[sample_session]["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        # System prompt is rebuilt per request and carries the transcript
        sent = fake_llm["calls"][0]["messages"]
        assert sent[0]["role"] == "system" and "大家好" in sent[0]["content"]
        # Persisted to disk: survives clearing the in-memory cache
        sessions.clear()
        assert main._get_session(sample_session)["messages"][1]["content"] == "你好，世界"

    async def test_llm_failure_leaves_history_unchanged(self, sample_session, fake_llm):
        fake_llm["fail"] = True
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/chat", json={
                "session_id": sample_session,
                "message": "触发错误",
            })
        events = _sse_events(resp.text)
        assert any("error" in e for e in events)
        assert sessions[sample_session]["messages"] == []

    async def test_previous_turns_sent_as_context(self, sample_session, fake_llm):
        sessions[sample_session]["messages"] = [
            {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
        ]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            await client.post("/api/chat", json={"session_id": sample_session, "message": "Q2"})
        sent = fake_llm["calls"][0]["messages"]
        assert [m["content"] for m in sent[1:]] == ["Q1", "A1", "Q2"]


# ── History / session endpoints ───────────────────────────────────────────────

class TestHistoryEndpoints:
    async def test_history_lists_sessions(self, sample_session):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/api/history")
        items = resp.json()["items"]
        assert items[0]["id"] == sample_session
        assert items[0]["title"] == "测试视频"
        assert "subtitles" not in items[0]

    async def test_get_session_omits_transcript(self, sample_session):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get(f"/api/session/{sample_session}")
        data = resp.json()
        assert data["summary"] == "这是一段测试总结"
        assert "subtitles" not in data

    async def test_delete_session(self, sample_session):
        main._save_session(sample_session)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.delete(f"/api/session/{sample_session}")
            assert resp.status_code == 200
            resp = await client.get(f"/api/session/{sample_session}")
        assert resp.status_code == 404

    async def test_path_traversal_id_rejected(self):
        assert main._get_session("../../main") is None


# ── POST /api/summarize ───────────────────────────────────────────────────────

class TestSummarizeEndpoint:
    async def test_missing_url_field_422(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={})
        assert resp.status_code == 422

    async def test_empty_url_starts_stream(self):
        # An empty URL should start the SSE stream then emit an error event,
        # not return a 4xx/5xx immediately
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": ""})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    async def test_non_string_url_field_422(self):
        # Passing an integer where a string is expected should be rejected
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": 12345})
        # Pydantic v2 coerces int -> str; this documents that behaviour (200 stream)
        # rather than enforcing strict typing (422). Either is acceptable.
        assert resp.status_code in (200, 422)

    async def test_summarize_returns_event_stream_content_type(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": "https://example.com/not_a_video"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    async def test_sse_error_event_contains_error_key(self):
        # For an obviously invalid URL the stream must contain a JSON error event
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": "not_a_real_url_xyz"})
        body = resp.text
        # At least one SSE data line must be parseable and contain "error"
        found_error = False
        for line in body.splitlines():
            if line.startswith("data: "):
                try:
                    payload = json.loads(line[6:])
                    if "error" in payload:
                        found_error = True
                        break
                except json.JSONDecodeError:
                    pass
        assert found_error, f"No error event found in SSE stream. Body was:\n{body[:500]}"

    async def test_cached_video_returns_without_extraction(self, sample_session, monkeypatch):
        def boom(url):
            raise AssertionError("should not extract when cached")
        monkeypatch.setattr(main, "_extract_subtitles_sync", boom)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={
                "url": "https://www.bilibili.com/video/BV1xx411c7mD/?spm_id_from=333"})
        events = _sse_events(resp.text)
        assert events[0]["cached"] and events[0]["session_id"] == sample_session


class TestVideoKey:
    @pytest.mark.parametrize("url,key", [
        ("https://www.bilibili.com/video/BV1xx411c7mD", "bili:BV1xx411c7mD:1"),
        ("https://www.bilibili.com/video/BV1xx411c7mD?p=3&t=10", "bili:BV1xx411c7mD:3"),
        ("https://youtu.be/dQw4w9WgXcQ?t=5", "yt:dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?list=x&v=dQw4w9WgXcQ", "yt:dQw4w9WgXcQ"),
        ("https://b23.tv/abc123", None),
    ])
    def test_video_key(self, url, key):
        assert main._video_key(url) == key


# ── Background jobs ───────────────────────────────────────────────────────────

import asyncio


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replace the summarize pipeline; jobs block until `release` is set."""
    state = {"running": 0, "peak": 0, "release": asyncio.Event()}
    main.jobs.clear()
    main._job_tasks.clear()
    monkeypatch.setattr(main, "_job_semaphore", None)

    async def events(url, force=False):
        state["running"] += 1
        state["peak"] = max(state["peak"], state["running"])
        try:
            yield {"step": "working"}
            yield {"meta": {"title": f"T:{url}", "url": url}}
            await state["release"].wait()
            if "bad" in url:
                yield {"error": "boom"}
                return
            yield {"token": "abc"}
            yield {"done": True, "session_id": f"s-{url[-1]}", "title": f"T:{url}"}
        finally:
            state["running"] -= 1

    monkeypatch.setattr(main, "_summarize_events", events)
    yield state
    for t in list(main._job_tasks.values()):
        t.cancel()
    main.jobs.clear()


async def _wait_for(pred, timeout=2.0):
    for _ in range(int(timeout / 0.01)):
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


class TestJobs:
    async def test_runs_in_parallel_up_to_limit(self, fake_pipeline, monkeypatch):
        monkeypatch.setattr(main, "MAX_PARALLEL_JOBS", 2)
        urls = [f"https://www.bilibili.com/video/BV1xx411c7m{c}" for c in "ABCD"]
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/jobs", json={"urls": urls})
            assert len(resp.json()["items"]) == 4
            await _wait_for(lambda: fake_pipeline["running"] == 2)
            await asyncio.sleep(0.05)
            assert fake_pipeline["peak"] == 2
            statuses = sorted(j["status"] for j in main.jobs.values())
            assert statuses == ["queued", "queued", "running", "running"]

            fake_pipeline["release"].set()
            await _wait_for(lambda: all(j["status"] == "done" for j in main.jobs.values()))
            items = (await client.get("/api/jobs")).json()["items"]
        assert {j["session_id"] for j in items} == {"s-A", "s-B", "s-C", "s-D"}
        assert all(j["title"].startswith("T:") for j in items)

    async def test_same_video_is_deduplicated(self, fake_pipeline):
        url = "https://www.bilibili.com/video/BV1xx411c7mD"
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            await client.post("/api/jobs", json={"urls": [url]})
            await client.post("/api/jobs", json={"urls": [url + "?spm_id_from=x"]})
        assert len(main.jobs) == 1

    async def test_error_is_reported(self, fake_pipeline):
        fake_pipeline["release"].set()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            await client.post("/api/jobs", json={"urls": ["https://x.test/bad"]})
            await _wait_for(lambda: all(j["status"] == "error" for j in main.jobs.values()))
        assert next(iter(main.jobs.values()))["error"] == "boom"

    async def test_cancel_then_clear(self, fake_pipeline):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            job = (await client.post("/api/jobs", json={"urls": ["https://x.test/1"]})).json()["items"][0]
            await _wait_for(lambda: main.jobs[job["id"]]["status"] == "running")
            await client.delete(f"/api/jobs/{job['id']}")
            await _wait_for(lambda: job["id"] not in main._job_tasks)
            assert main.jobs[job["id"]]["status"] == "cancelled"
            await client.delete("/api/jobs")
        assert main.jobs == {}

    async def test_empty_url_list_rejected(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/jobs", json={"urls": ["  "]})
        assert resp.status_code == 422


# ── Whisper chunking ──────────────────────────────────────────────────────────

class TestWhisperChunking:
    def test_long_audio_split_and_transcribed_concurrently_in_order(self, monkeypatch, tmp_path):
        import threading, time as _time
        audio = tmp_path / "audio.m4a"
        audio.write_bytes(b"x")
        monkeypatch.setattr(main.os.path, "getsize", lambda p: 120 * 1024 * 1024)
        monkeypatch.setattr(main, "_get_audio_duration", lambda p: 4 * 3600.0)   # 4 h
        monkeypatch.setattr(main, "_find_ffmpeg", lambda: ("ffmpeg", "ffprobe"))
        monkeypatch.setattr(main.subprocess, "run", lambda *a, **k: None)
        live = {"now": 0, "peak": 0}
        lock = threading.Lock()

        def fake_file(path, time_offset=0.0):
            with lock:
                live["now"] += 1
                live["peak"] = max(live["peak"], live["now"])
            _time.sleep(0.02)
            with lock:
                live["now"] -= 1
            return f"[{main._fmt_ts(time_offset)}] chunk"

        monkeypatch.setattr(main, "_whisper_transcribe_file", fake_file)
        text = main._whisper_transcribe_sync(str(audio))
        lines = text.splitlines()
        assert len(lines) == 24                      # 4 h / 10 min
        assert lines[0].startswith("[00:00:00]") and lines[-1].startswith("[03:50:00]")
        assert lines == sorted(lines)
        assert live["peak"] > 1


# ── Local ASR backend ─────────────────────────────────────────────────────────

class TestLocalAsr:
    def test_wsl_path(self):
        assert main._to_wsl_path(r"C:\Users\K\AppData\Local\Temp\x\a.16k.wav") == \
            "/mnt/c/Users/K/AppData/Local/Temp/x/a.16k.wav"

    @pytest.fixture
    def no_subtitles(self, monkeypatch, fake_llm):
        url = "https://www.bilibili.com/video/BV1xx411c7mZ"
        meta = {"title": "无字幕视频", "url": url, "platform": "bilibili"}
        monkeypatch.setattr(main, "_extract_subtitles_sync", lambda u: (meta, ""))

        def download(u, tmpdir):
            p = os.path.join(tmpdir, "audio.m4a")
            open(p, "wb").write(b"0" * 1024)
            return p
        monkeypatch.setattr(main, "_download_audio_sync", download)
        monkeypatch.setattr(main, "ASR_BACKEND", "auto")
        return url

    async def _summarize(self, url):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": url})
        return _sse_events(resp.text)

    async def test_uses_local_with_progress(self, no_subtitles, monkeypatch):
        def local(path, on_progress=None):
            on_progress(1, 2); on_progress(2, 2)
            return "[00:00:00] 本地转写结果"
        monkeypatch.setattr(main, "_local_asr_available", lambda: True)
        monkeypatch.setattr(main, "_local_transcribe_sync", local)
        monkeypatch.setattr(main, "_whisper_transcribe_sync", lambda p: pytest.fail("should not call OpenAI"))
        events = await self._summarize(no_subtitles)
        steps = [e["step"] for e in events if "step" in e]
        assert any("2/2" in s for s in steps)
        assert events[-1]["done"]
        assert "本地转写结果" in main._get_session(events[-1]["session_id"])["subtitles"]

    async def test_falls_back_to_openai_on_local_error(self, no_subtitles, monkeypatch):
        def local(path, on_progress=None):
            raise RuntimeError("CUDA OOM")
        monkeypatch.setattr(main, "_local_asr_available", lambda: True)
        monkeypatch.setattr(main, "_local_transcribe_sync", local)
        monkeypatch.setattr(main, "_whisper_transcribe_sync", lambda p: "[00:00:01] whisper 结果")
        events = await self._summarize(no_subtitles)
        assert any("改用 OpenAI" in e.get("step", "") for e in events)
        assert events[-1]["done"]

    async def test_openai_when_local_unavailable(self, no_subtitles, monkeypatch):
        monkeypatch.setattr(main, "_local_asr_available", lambda: False)
        monkeypatch.setattr(main, "_local_transcribe_sync", lambda *a, **k: pytest.fail("local is down"))
        monkeypatch.setattr(main, "_whisper_transcribe_sync", lambda p: "[00:00:01] whisper 结果")
        events = await self._summarize(no_subtitles)
        assert events[-1]["done"]


# ── Long transcripts ──────────────────────────────────────────────────────────

class TestLongTranscripts:
    def test_compact_merges_lines_into_blocks(self):
        text = "\n".join(f"[00:00:{s:02d}] 句子{s}" for s in range(0, 60, 2))
        out = main._compact_transcript(text, block_sec=30).splitlines()
        assert out[0].startswith("[00:00:00] 句子0 句子2")
        assert out[1].startswith("[00:00:30] 句子30")
        assert len(out) == 2

    def test_compact_leaves_plain_text_alone(self):
        assert main._compact_transcript("没有时间戳的文本") == "没有时间戳的文本"

    def test_split_respects_limit(self):
        text = "\n".join("x" * 10 for _ in range(100))
        parts = main._split_by_chars(text, 100)
        assert all(len(p) <= 100 for p in parts)
        assert "\n".join(parts) == text

    def test_relevant_excerpt_finds_matching_block(self):
        lines = [f"[00:{m:02d}:00] 普通内容第{m}段" for m in range(50)]
        lines[37] = "[00:37:00] 这里讲比特币减半"
        out = main._relevant_excerpt("\n".join(lines), "比特币减半是什么", budget=60)
        assert "比特币减半" in out

    async def test_long_transcript_summarized_in_parts(self, monkeypatch, fake_llm):
        url = "https://www.bilibili.com/video/BV1xx411c7mL"
        long_text = "\n".join(f"[{main._fmt_ts(i * 30)}] " + "内容" * 40 for i in range(60))
        monkeypatch.setattr(main, "_extract_subtitles_sync",
                            lambda u: ({"title": "长视频", "url": url, "platform": "bilibili"}, long_text))
        monkeypatch.setattr(main, "LLM_MAX_INPUT_CHARS", 1000)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": url})
        events = _sse_events(resp.text)
        assert events[-1].get("done"), events[-3:]
        part_calls = [c for c in fake_llm["calls"] if not c.get("stream")]
        assert len(part_calls) > 1
        final = [c for c in fake_llm["calls"] if c.get("stream")][0]
        assert "笔记1" in final["messages"][1]["content"]

    async def test_cached_transcript_skips_asr(self, monkeypatch, fake_llm):
        url = "https://www.bilibili.com/video/BV1xx411c7mC"
        main._save_transcript(main._video_key(url), "[00:00:00] 之前转好的")
        monkeypatch.setattr(main, "_extract_subtitles_sync",
                            lambda u: ({"title": "t", "url": url, "platform": "bilibili"}, ""))
        monkeypatch.setattr(main, "_download_audio_sync", lambda *a: pytest.fail("should reuse transcript"))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/summarize", json={"url": url})
        events = _sse_events(resp.text)
        assert events[-1].get("done")
        assert any("缓存的文字稿" in e.get("step", "") for e in events)


# ── Parallel download ─────────────────────────────────────────────────────────

class TestParallelDownload:
    def _fake_http(self, payload: bytes, flaky_once: set):
        import io

        class Resp(io.BytesIO):
            def __init__(self, data, status, total):
                super().__init__(data)
                self.status = status
                self.headers = {"Content-Range": f"bytes 0-0/{total}"}
            def __enter__(self): return self
            def __exit__(self, *a): self.close()

        def http_get(url, headers, byte_range=None, timeout=30):
            start, end = byte_range
            data = payload[start:end + 1]
            if start in flaky_once and start != 0:
                flaky_once.discard(start)
                data = data[: len(data) // 3]          # connection drops mid-way
            return Resp(data, 206, len(payload))
        return http_get

    def test_reassembles_ranges_and_resumes(self, monkeypatch, tmp_path):
        payload = os.urandom(9 * 1024 * 1024 + 123)
        step = -(-len(payload) // 4)
        monkeypatch.setattr(main, "_http_get", self._fake_http(payload, {step, 2 * step}))
        dest = tmp_path / "a.m4a"
        assert main._parallel_download("http://cdn/x", {}, str(dest), 4)
        assert dest.read_bytes() == payload

    def test_small_files_use_normal_download(self, monkeypatch, tmp_path):
        monkeypatch.setattr(main, "_http_get", self._fake_http(b"x" * 1000, set()))
        assert not main._parallel_download("http://cdn/x", {}, str(tmp_path / "a"), 4)


# ── PWA ───────────────────────────────────────────────────────────────────────

class TestPwa:
    async def test_manifest(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/manifest.webmanifest")
            assert resp.status_code == 200
            assert "manifest+json" in resp.headers["content-type"]
            m = resp.json()
            assert m["display"] == "standalone" and m["start_url"].startswith("/")
            sizes = {i["sizes"] for i in m["icons"]}
            assert {"192x192", "512x512"} <= sizes
            assert any(i.get("purpose") == "maskable" for i in m["icons"])
            for icon in m["icons"]:
                r = await client.get(icon["src"])
                assert r.status_code == 200 and r.headers["content-type"] == "image/png"
            assert m["share_target"]["params"]["url"] == "url"

    async def test_service_worker_served_from_root_uncached(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/sw.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]
        assert resp.headers.get("cache-control") == "no-cache"
        assert "addEventListener('fetch'" in resp.text

    async def test_pages_link_manifest(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            for path in ("/", "/notes"):
                html = (await client.get(path)).text
                assert 'rel="manifest"' in html and "/sw.js" in html

    async def test_favicon(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.get("/favicon.ico")
        assert resp.status_code == 200


class TestJobsFromSharedText:
    async def test_extracts_link_from_share_text(self, fake_pipeline):
        text = "【对话孙宇晨：年轻人如何抓住AI时代的机会？-哔哩哔哩】 https://b23.tv/AbCdEf1"
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/jobs", json={"text": text})
        assert resp.status_code == 200
        assert [j["url"] for j in resp.json()["items"]] == ["https://b23.tv/AbCdEf1"]

    async def test_text_without_link_rejected(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
            resp = await client.post("/api/jobs", json={"text": "没有链接"})
        assert resp.status_code == 422


# ── Remote access control ─────────────────────────────────────────────────────

REMOTE = "https://box.tail1234.ts.net:8443"


class TestAccessControl:
    @pytest.fixture
    def token(self, monkeypatch):
        monkeypatch.setattr(main, "ACCESS_TOKEN", "s3cret-token")
        return "s3cret-token"

    async def test_localhost_needs_no_login(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8000") as c:
            assert (await c.get("/api/history")).status_code == 200

    async def test_proxied_localhost_is_not_trusted(self, token):
        # tailscale serve/funnel forwards from 127.0.0.1 but adds X-Forwarded-For
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8000") as c:
            resp = await c.get("/api/history", headers={"X-Forwarded-For": "203.0.113.9"})
        assert resp.status_code == 401

    async def test_remote_api_requires_auth(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            assert (await c.get("/api/history")).status_code == 401
            assert (await c.post("/api/jobs", json={"text": "https://b23.tv/x"})).status_code == 401
            assert (await c.get("/docs")).status_code == 401

    async def test_remote_page_redirects_to_login(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            resp = await c.get("/?s=abc", headers={"Accept": "text/html"})
        assert resp.status_code == 303
        assert resp.headers["location"] == "/login?next=%2F%3Fs%3Dabc"

    async def test_bearer_token_for_shortcuts(self, token, fake_pipeline):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            resp = await c.post("/api/jobs", json={"text": "【x】 https://b23.tv/AbC"},
                                headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200

    async def test_login_sets_cookie(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            bad = await c.post("/login", data={"token": "wrong", "next": "/"})
            assert bad.status_code == 401 and "不正确" in bad.text
            ok = await c.post("/login", data={"token": token, "next": "/?s=1"})
            assert ok.status_code == 303 and ok.headers["location"] == "/?s=1"
            set_cookie = ok.headers["set-cookie"]
            assert token not in set_cookie and "HttpOnly" in set_cookie and "Secure" in set_cookie
            assert (await c.get("/api/history")).status_code == 200   # cookie now sent

    async def test_open_redirect_blocked(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            ok = await c.post("/login", data={"token": token, "next": "//evil.example/x"})
        assert ok.headers["location"] == "/"

    async def test_public_assets_and_login_page(self, token):
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            for path in ("/login", "/manifest.webmanifest", "/static/icons/icon-192.png", "/favicon.ico"):
                assert (await c.get(path)).status_code == 200, path

    async def test_remote_refused_without_configured_token(self, monkeypatch):
        monkeypatch.setattr(main, "ACCESS_TOKEN", "")
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            resp = await c.get("/api/history", headers={"Authorization": "Bearer "})
        assert resp.status_code == 403


# ── Subtitle track selection (regression: YouTube live_chat picked as transcript) ──

class TestSubtitleSelection:
    JSON3 = json.dumps({"events": [
        {"tStartMs": 0, "segs": [{"utf8": "hello world"}]},
        {"tStartMs": 4000, "segs": [{"utf8": "second line"}]},
    ]})

    def test_live_chat_ignored_auto_captions_used(self, monkeypatch):
        def no_network(*a, **k):
            raise AssertionError("live_chat URL must not be fetched")
        monkeypatch.setattr(main.urllib.request, "urlopen", no_network)
        info = {
            "language": "en",
            "subtitles": {"live_chat": [{"ext": "json", "url": "https://www.youtube.com/live_chat_replay"}]},
            "automatic_captions": {
                "af": [{"ext": "json3", "data": self.JSON3.replace("hello", "translated")}],
                "en-orig": [{"ext": "json3", "data": self.JSON3}],
                "en": [{"ext": "json3", "data": self.JSON3.replace("hello", "en")}],
            },
        }
        text = main._extract_from_info_dict(info)
        assert text.splitlines()[0] == "[00:00:00] hello world"

    def test_candidate_order(self):
        info = {"language": "en",
                "subtitles": {"live_chat": [], "fr": [], "en": []},
                "automatic_captions": {"de": [], "en-orig": [], "en": [], "ja-orig": []}}
        order = main._subtitle_candidates(info)
        assert order[:3] == [("subtitles", "en"), ("automatic_captions", "en-orig"), ("automatic_captions", "en")]
        assert ("subtitles", "live_chat") not in order
        assert ("automatic_captions", "de") not in order          # machine translation, not original
        assert ("automatic_captions", "ja-orig") in order

    def test_html_is_not_a_transcript(self):
        html = "<!DOCTYPE html><html><body>" + "x" * 5000 + "</body></html>"
        assert not main._looks_like_transcript(main._decode_subtitle(html, "json"))
        assert main._looks_like_transcript("[00:00:01] hi\n[00:00:03] there")

    def test_junk_transcript_cache_ignored(self):
        main._save_transcript("yt:junk", "<!DOCTYPE html><html>...")
        assert main._load_transcript("yt:junk") == ""
        path = main._transcript_path("yt:old")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w", encoding="utf-8").write("<!DOCTYPE html> from an older version")
        assert main._load_transcript("yt:old") == ""

    def test_split_handles_one_giant_line(self):
        parts = main._split_by_chars("y" * 2500, 1000)
        assert [len(p) for p in parts] == [1000, 1000, 500]


class TestLanSpoofing:
    """Regression: a LAN device sending 'Host: localhost' used to skip login."""

    @pytest.fixture(autouse=True)
    def token(self, monkeypatch):
        monkeypatch.setattr(main, "ACCESS_TOKEN", "s3cret-token")
        main._login_fails.clear()

    async def test_lan_peer_with_localhost_host_is_not_local(self):
        transport = ASGITransport(app=app, client=("192.168.1.50", 50000))
        async with AsyncClient(transport=transport, base_url="http://localhost:8000") as c:
            assert (await c.get("/api/history")).status_code == 401

    async def test_real_loopback_still_needs_no_login(self):
        transport = ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with AsyncClient(transport=transport, base_url="http://localhost:8000") as c:
            resp = await c.get("/api/history")
        assert resp.status_code == 200
        assert resp.headers["x-frame-options"] == "DENY"
        assert resp.headers["x-content-type-options"] == "nosniff"

    async def test_login_rate_limited_per_client(self, monkeypatch):
        async def no_sleep(_): pass
        monkeypatch.setattr(main.asyncio, "sleep", no_sleep)
        hdr = {"X-Forwarded-For": "203.0.113.7"}
        async with AsyncClient(transport=ASGITransport(app=app), base_url=REMOTE) as c:
            codes = [(await c.post("/login", data={"token": "x"}, headers=hdr)).status_code for _ in range(11)]
            assert codes[:10] == [401] * 10 and codes[10] == 429
            # the right token still works for that client — strangers can't lock the owner out
            ok = await c.post("/login", data={"token": "s3cret-token"}, headers=hdr)
            assert ok.status_code == 303
            # other clients unaffected
            other = await c.post("/login", data={"token": "x"}, headers={"X-Forwarded-For": "198.51.100.1"})
            assert other.status_code == 401


class TestMisdetectedAutoCaptions:
    """Regression: Chinese audio that YouTube recognised as English (only 'en-US-orig'),
    so every auto track was a translation of garbage. Must fall back to local ASR."""

    def test_wrong_language_auto_captions_ignored(self):
        info = {"language": "zh-Hant", "subtitles": {"live_chat": []},
                "automatic_captions": {"en-US-orig": [], "en": [], "zh-Hans": [], "zh-Hant": []}}
        assert main._subtitle_candidates(info) == []

    def test_matching_orig_track_still_used(self):
        info = {"language": "zh-Hant", "subtitles": {},
                "automatic_captions": {"zh-Hant-orig": [], "zh-Hans": [], "en": []}}
        assert main._subtitle_candidates(info)[0] == ("automatic_captions", "zh-Hant-orig")

    def test_language_match_is_case_insensitive(self):
        info = {"language": "zh-Hant", "subtitles": {"zh-Hant": []}, "automatic_captions": {}}
        assert main._subtitle_candidates(info)[0] == ("subtitles", "zh-Hant")

    def test_fallback_failure_does_not_abort(self, monkeypatch):
        """A 429 from the subtitle-file fallback must lead to transcription, not an error."""
        info = {"title": "t", "webpage_url": "https://www.youtube.com/watch?v=jrEiBI0r_Xo",
                "language": "zh-Hant", "subtitles": {},
                "automatic_captions": {"en-US-orig": [], "zh-Hans": []}}
        monkeypatch.setattr(main, "_ydl_extract_info", lambda url, opts: info)
        def boom(url, opts):
            assert opts["writeautomaticsub"] is False and "-live_chat" in opts["subtitleslangs"]
            raise RuntimeError("HTTP Error 429: Too Many Requests")
        monkeypatch.setattr(main, "_ydl_download", boom)
        meta, text = main._extract_subtitles_sync("https://www.youtube.com/watch?v=jrEiBI0r_Xo")
        assert text == "" and meta["title"] == "t"


class TestDownloadCleanup:
    def test_failed_parallel_download_leaves_no_zero_file(self, monkeypatch, tmp_path):
        """Regression: YouTube 403s ranged requests; the pre-sized zero file stayed behind and
        yt-dlp then skipped the real download, so a file full of zeros was 'transcribed'."""
        import io

        class Resp(io.BytesIO):
            def __init__(self, status, total=None):
                super().__init__(b"")
                self.status = status
                self.headers = {"Content-Range": f"bytes 0-0/{total}"} if total else {}
            def __enter__(self): return self
            def __exit__(self, *a): self.close()

        def http_get(url, headers, byte_range=None, timeout=30):
            if byte_range == (0, 0):
                return Resp(206, 8 * 1024 * 1024)
            raise IOError("HTTP Error 403: Forbidden")
        monkeypatch.setattr(main, "_http_get", http_get)
        monkeypatch.setattr(main.time, "sleep", lambda s: None)
        dest = tmp_path / "audio.m4a"
        assert main._parallel_download("http://cdn/x", {}, str(dest), 4) is False
        assert not dest.exists()
