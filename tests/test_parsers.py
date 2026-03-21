"""
Tests for subtitle parsers and timestamp utilities in main.py.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from main import _fmt_ts, parse_srt, parse_vtt, parse_json3, parse_bili_json, _decode_subtitle


# ── _fmt_ts ───────────────────────────────────────────────────────────────────

class TestFmtTs:
    def test_zero(self):
        assert _fmt_ts(0) == "00:00:00"

    def test_seconds_only(self):
        assert _fmt_ts(65) == "00:01:05"

    def test_hours(self):
        assert _fmt_ts(3661) == "01:01:01"

    def test_float_truncated(self):
        assert _fmt_ts(59.9) == "00:00:59"

    def test_large_value(self):
        assert _fmt_ts(7199) == "01:59:59"

    def test_negative_input_does_not_crash(self):
        # Negative seconds (e.g. bad Whisper offset) should not raise; behaviour
        # is undefined but must not throw.
        result = _fmt_ts(-1)
        assert isinstance(result, str)


# ── parse_srt ─────────────────────────────────────────────────────────────────

class TestParseSrt:
    def test_basic(self):
        srt = "1\n00:00:05,000 --> 00:00:10,000\n大家好\n\n2\n00:00:12,000 --> 00:00:15,000\n欢迎来到今天的视频\n"
        result = parse_srt(srt)
        assert "[00:00:05] 大家好" in result
        assert "[00:00:12] 欢迎来到今天的视频" in result

    def test_multiline_block_joined(self):
        srt = "1\n00:00:05,000 --> 00:00:10,000\n第一行\n第二行\n"
        result = parse_srt(srt)
        assert "[00:00:05] 第一行 第二行" in result

    def test_empty_input(self):
        assert parse_srt("") == ""

    def test_no_timestamps_fallback(self):
        # Plain text with no SRT format — should return text, not crash
        result = parse_srt("just some plain text\nno timestamps here")
        assert "plain text" in result

    def test_dot_separator(self):
        srt = "1\n00:00:05.000 --> 00:00:10.000\n内容\n"
        result = parse_srt(srt)
        assert "[00:00:05]" in result

    def test_whitespace_only_input(self):
        # Should return empty string, not crash
        assert parse_srt("   \n\n  ").strip() == ""

    def test_last_block_flushed_without_trailing_newline(self):
        # Bug check: last block is appended via the post-loop guard; verify it
        # works even when there is no trailing blank line.
        srt = "1\n00:00:01,000 --> 00:00:02,000\n仅一块"
        result = parse_srt(srt)
        assert "[00:00:01] 仅一块" in result

    def test_html_tags_in_content_passed_through(self):
        # SRT files from some sources include <i> tags; parser should not crash
        srt = "1\n00:00:01,000 --> 00:00:02,000\n<i>斜体内容</i>\n"
        result = parse_srt(srt)
        assert result  # must produce something, not empty


# ── parse_vtt ─────────────────────────────────────────────────────────────────

class TestParseVtt:
    def test_basic(self):
        vtt = "WEBVTT\n\n00:00:05.000 --> 00:00:10.000\n大家好\n"
        result = parse_vtt(vtt)
        assert "[00:00:05] 大家好" in result

    def test_hours_in_timestamp(self):
        vtt = "WEBVTT\n\n01:02:03.000 --> 01:02:08.000\n内容\n"
        result = parse_vtt(vtt)
        assert "[01:02:03]" in result

    def test_short_timestamp_mm_ss(self):
        # VTT allows MM:SS.mmm format (no hours)
        vtt = "WEBVTT\n\n02:30.000 --> 02:35.000\n短时间戳\n"
        result = parse_vtt(vtt)
        assert "[00:02:30]" in result

    def test_webvtt_header_stripped(self):
        vtt = "WEBVTT\nNOTE this is a comment\n\n00:00:01.000 --> 00:00:02.000\n内容\n"
        result = parse_vtt(vtt)
        assert "NOTE" not in result
        assert "WEBVTT" not in result

    def test_empty(self):
        assert parse_vtt("") == ""

    def test_cue_identifier_line_not_included_in_text(self):
        # VTT cues can have an optional identifier line (plain text before the
        # timestamp). The parser skips WEBVTT/NOTE lines but does NOT skip
        # arbitrary cue-identifier lines — expose this gap.
        vtt = "WEBVTT\n\ncue1\n00:00:01.000 --> 00:00:02.000\n内容\n"
        result = parse_vtt(vtt)
        # "cue1" is not a timestamp and not WEBVTT/NOTE — it leaks into output
        # This documents current (broken) behaviour so a fix can be tracked.
        assert "[00:00:01] 内容" in result  # correct content must still appear

    def test_vtt_with_position_cue_settings_ignored(self):
        # Cue timing lines can have settings after --> e.g. "align:start"
        vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000 align:start position:10%\n内容\n"
        result = parse_vtt(vtt)
        assert "[00:00:01] 内容" in result


# ── parse_json3 ───────────────────────────────────────────────────────────────

class TestParseJson3:
    def test_basic(self):
        import json
        data = {"events": [
            {"tStartMs": 5000, "segs": [{"utf8": "大家好"}]},
            {"tStartMs": 12000, "segs": [{"utf8": "欢迎"}]},
        ]}
        result = parse_json3(json.dumps(data))
        assert "[00:00:05] 大家好" in result
        assert "[00:00:12] 欢迎" in result

    def test_newline_segs_skipped(self):
        import json
        data = {"events": [
            {"tStartMs": 0, "segs": [{"utf8": "\n"}, {"utf8": "内容"}]},
        ]}
        result = parse_json3(json.dumps(data))
        assert result == "[00:00:00] 内容"

    def test_invalid_json_returns_original(self):
        bad = "not json at all"
        assert parse_json3(bad) == bad

    def test_empty_events(self):
        import json
        assert parse_json3(json.dumps({"events": []})) == ""

    def test_missing_tStartMs_defaults_to_zero(self):
        # tStartMs missing — defaults to 0 via .get("tStartMs", 0)
        import json
        data = {"events": [{"segs": [{"utf8": "内容"}]}]}
        result = parse_json3(json.dumps(data))
        assert "[00:00:00] 内容" in result

    def test_event_with_no_segs_key_skipped_not_crash(self):
        # An event dict missing "segs" entirely should not crash
        import json
        data = {"events": [
            {"tStartMs": 1000},
            {"tStartMs": 2000, "segs": [{"utf8": "正常"}]},
        ]}
        result = parse_json3(json.dumps(data))
        assert "[00:00:02] 正常" in result

    def test_event_segs_with_missing_utf8_key_skipped(self):
        # A seg that has no "utf8" key should be filtered out cleanly
        import json
        data = {"events": [
            {"tStartMs": 1000, "segs": [{"other_key": "x"}, {"utf8": "可见"}]},
        ]}
        result = parse_json3(json.dumps(data))
        assert "可见" in result


# ── parse_bili_json ───────────────────────────────────────────────────────────

class TestParseBiliJson:
    def test_basic(self):
        import json
        data = {"body": [
            {"from": 5.0, "to": 8.0, "content": "大家好"},
            {"from": 65.0, "to": 70.0, "content": "欢迎"},
        ]}
        result = parse_bili_json(json.dumps(data))
        assert "[00:00:05] 大家好" in result
        assert "[00:01:05] 欢迎" in result

    def test_empty_content_skipped(self):
        import json
        data = {"body": [
            {"from": 1.0, "content": ""},
            {"from": 2.0, "content": "有内容"},
        ]}
        result = parse_bili_json(json.dumps(data))
        assert result == "[00:00:02] 有内容"

    def test_invalid_json_returns_original(self):
        bad = "not json"
        assert parse_bili_json(bad) == bad

    def test_empty_body(self):
        import json
        assert parse_bili_json(json.dumps({"body": []})) == ""

    def test_missing_from_field_defaults_to_zero(self):
        # "from" key absent — defaults to 0 via .get("from", 0)
        import json
        data = {"body": [{"content": "内容"}]}
        result = parse_bili_json(json.dumps(data))
        assert "[00:00:00] 内容" in result


# ── _decode_subtitle auto-detection ──────────────────────────────────────────

class TestDecodeSubtitle:
    def test_ext_vtt_routes_to_parse_vtt(self):
        vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n内容\n"
        result = _decode_subtitle(vtt, "vtt")
        assert "[00:00:01]" in result

    def test_ext_srt_routes_to_parse_srt(self):
        srt = "1\n00:00:01,000 --> 00:00:02,000\n内容\n"
        result = _decode_subtitle(srt, "srt")
        assert "[00:00:01]" in result

    def test_ext_json_with_events_key_routes_to_json3(self):
        import json
        data = {"events": [{"tStartMs": 1000, "segs": [{"utf8": "内容"}]}]}
        result = _decode_subtitle(json.dumps(data), "json")
        assert "[00:00:01]" in result

    def test_ext_json_with_body_key_routes_to_bili_json(self):
        import json
        data = {"body": [{"from": 1.0, "content": "内容"}]}
        result = _decode_subtitle(json.dumps(data), "json")
        assert "[00:00:01]" in result

    def test_auto_detect_webvtt_from_content(self):
        vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n内容\n"
        result = _decode_subtitle(vtt, "")   # no extension hint
        assert "[00:00:01]" in result

    def test_auto_detect_json3_from_content(self):
        import json
        data = {"events": [{"tStartMs": 1000, "segs": [{"utf8": "内容"}]}]}
        result = _decode_subtitle(json.dumps(data), "")
        assert "[00:00:01]" in result

    def test_ext_json_invalid_json_falls_back_to_srt(self):
        # When ext="json" but content is not valid JSON, should fall back to
        # parse_srt (which may produce empty/plain output) without crashing.
        result = _decode_subtitle("not json at all", "json")
        assert isinstance(result, str)

    def test_unknown_ext_falls_back_to_parse_srt(self):
        # Completely unknown extension: falls back to parse_srt
        srt = "1\n00:00:01,000 --> 00:00:02,000\n内容\n"
        result = _decode_subtitle(srt, "xyz")
        assert "[00:00:01]" in result
