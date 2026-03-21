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
from main import app, sessions


@pytest.fixture(autouse=True)
def clear_sessions():
    """Reset session store between tests."""
    sessions.clear()
    yield
    sessions.clear()


@pytest.fixture
def sample_session():
    """Insert a fake session directly for endpoint tests."""
    sid = "test-session-123"
    sessions[sid] = {
        "title": "测试视频",
        "summary": "这是一段测试总结",
        "subtitles": "[00:00:05] 大家好\n[00:00:10] 欢迎来到今天的视频",
        "messages": [{"role": "system", "content": "system prompt"}],
    }
    return sid


# ── GET / ─────────────────────────────────────────────────────────────────────

class TestServeIndex:
    async def test_returns_html(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


# ── GET /notes ────────────────────────────────────────────────────────────────

class TestServeNotes:
    async def test_notes_page_returns_html(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/notes")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


# ── GET /api/transcript/{session_id} ─────────────────────────────────────────

class TestTranscriptEndpoint:
    async def test_valid_session(self, sample_session):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/api/transcript/{sample_session}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["title"] == "测试视频"
        assert "[00:00:05]" in data["transcript"]

    async def test_missing_session_404(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/transcript/nonexistent-id")
        assert resp.status_code == 404

    async def test_empty_session_id(self):
        # Should 404, not 500
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/transcript/")
        assert resp.status_code in (404, 405)

    async def test_very_long_session_id_does_not_crash(self):
        # A 2000-char session_id should simply 404, not 500/crash
        long_id = "x" * 2000
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/api/transcript/{long_id}")
        assert resp.status_code == 404

    async def test_session_id_with_special_chars_404(self):
        # Path-encoded special chars should resolve to 404, not 500
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/transcript/abc%00def")
        assert resp.status_code in (404, 422)


# ── POST /api/chat ────────────────────────────────────────────────────────────

class TestChatEndpoint:
    async def test_missing_session_404(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={
                "session_id": "does-not-exist",
                "message": "你好",
            })
        assert resp.status_code == 404

    async def test_missing_fields_422(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={"session_id": "abc"})
        assert resp.status_code == 422

    async def test_empty_message_body(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={})
        assert resp.status_code == 422

    async def test_whitespace_only_message_accepted_by_api(self, sample_session):
        # The API itself accepts whitespace messages (no server-side validation);
        # this test documents current behaviour — the LLM call would proceed.
        # We mock nothing, so it will 500 (LLM unreachable in test env) OR 200.
        # The key assertion: it must NOT be a 422 (schema rejects it).
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={
                "session_id": sample_session,
                "message": "   ",
            })
        # Schema passes it through; real LLM call will either succeed (200) or
        # fail with 500. It must not be 422.
        assert resp.status_code != 422

    async def test_very_long_message_not_rejected_by_schema(self, sample_session):
        # No message length validation: 10 000 char message must not be 422.
        long_msg = "问" * 10000
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={
                "session_id": sample_session,
                "message": long_msg,
            })
        assert resp.status_code != 422

    async def test_chat_session_message_count_grows(self, sample_session):
        # After a failed real-LLM call the message must be popped back off.
        # Verify the pop-on-error path: message count should not grow on 500.
        initial_count = len(sessions[sample_session]["messages"])
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/chat", json={
                "session_id": sample_session,
                "message": "触发500",
            })
        if resp.status_code == 500:
            # Error path — message should have been popped
            assert len(sessions[sample_session]["messages"]) == initial_count
        # If 200 (real LLM somehow accessible), count should be initial + 2
        elif resp.status_code == 200:
            assert len(sessions[sample_session]["messages"]) == initial_count + 2


# ── POST /api/summarize ───────────────────────────────────────────────────────

class TestSummarizeEndpoint:
    async def test_missing_url_field_422(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/summarize", json={})
        assert resp.status_code == 422

    async def test_empty_url_starts_stream(self):
        # An empty URL should start the SSE stream then emit an error event,
        # not return a 4xx/5xx immediately
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/summarize", json={"url": ""})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    async def test_non_string_url_field_422(self):
        # Passing an integer where a string is expected should be rejected
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/summarize", json={"url": 12345})
        # Pydantic v2 coerces int -> str; this documents that behaviour (200 stream)
        # rather than enforcing strict typing (422). Either is acceptable.
        assert resp.status_code in (200, 422)

    async def test_summarize_returns_event_stream_content_type(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/summarize", json={"url": "https://example.com/not_a_video"})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

    async def test_sse_error_event_contains_error_key(self):
        # For an obviously invalid URL the stream must contain a JSON error event
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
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
