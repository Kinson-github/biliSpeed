# BiliSpeed

A web app that summarizes Bilibili and YouTube videos using AI. Paste a video URL, get a timestamped summary, and chat with the AI about the video content.

## Features

- **Video Summarization** — Paste a Bilibili or YouTube URL and get an AI-generated summary with clickable timestamps
- **Multi-source Subtitles** — Automatically extracts subtitles (SRT, VTT, JSON3, Bilibili JSON) or falls back to Whisper speech-to-text
- **Streaming Output** — Real-time SSE streaming shows the summary as it's being generated
- **Embedded Player** — Watch the video side-by-side with the summary; click any timestamp to jump to that moment
- **Chat with Context** — Ask follow-up questions about the video content with full transcript context
- **View Transcript** — Toggle the raw transcript with timestamps
- **History & Cache** — Summaries and chat are saved to `data/`; re-opening the same video is instant and free. Browse/search/delete past videos from the 🕘 History drawer, and share `/?s=<id>` links
- **Parallel Queue** — Paste several links at once (or click ➕ 加入队列); videos are processed in the background, `MAX_PARALLEL_JOBS` at a time
- **Local GPU Transcription** — Optional Qwen3-ASR service in WSL (~70× realtime on an RTX 5090), falls back to OpenAI Whisper
- **Installable PWA** — Install from Chrome/Edge (📲 button or address-bar icon); works offline for past summaries and notes; on Android, share a link from the Bilibili/YouTube app straight to BiliSpeed
- **Export** — Copy the summary as Markdown or download a `.md` file
- **Notes Page** — Rich text editor (Quill.js) with adjustable video player for taking notes while watching

## Tech Stack

- **Backend**: Python / FastAPI
- **Frontend**: Vanilla JavaScript + CSS (no framework)
- **AI**: OpenAI-compatible API (GPT-4o-mini default)
- **Subtitles**: yt-dlp for extraction, Whisper API for speech-to-text
- **Audio Processing**: FFmpeg for chunked audio splitting

## Quick Start

### Prerequisites

- Python 3.10+
- FFmpeg installed and in PATH
- An OpenAI API key (or compatible endpoint)

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/biliSpeed.git
cd biliSpeed

# Install dependencies
pip install -r requirements.txt

# Set your API key
export OPENAI_API_KEY="your-key-here"

# Optional: use a custom LLM endpoint
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="gpt-4o-mini"

# Optional: separate Whisper endpoint (if your LLM provider has no audio API)
export WHISPER_API_KEY="..."
export WHISPER_BASE_URL="https://api.openai.com/v1"

# Run the server
python main.py
```

Open http://localhost:8000 in your browser.

## Install as an App (PWA)

Open http://localhost:8000 in Chrome or Edge and click **📲 安装应用** (or the install icon in the
address bar). The installed app opens in its own window; past summaries, transcripts and notes
stay readable offline. Browsers only allow installation from `localhost` or HTTPS.

### Remote access (phone)

Requests to `localhost` need no login. Anything else (Tailscale serve/funnel, LAN) must log in
with `BILISPEED_ACCESS_TOKEN` from `.env` (login page sets a 1-year cookie), or send
`Authorization: Bearer <token>` — e.g. from an iOS Shortcut that POSTs `{"text": <shared text>}`
to `/api/jobs`. Without a token configured, remote access is refused.

```bash
tailscale funnel --bg --https=8443 http://127.0.0.1:8000   # public HTTPS
tailscale funnel --https=8443 off                          # turn it off again
```

## Local GPU Transcription (optional)

Videos without subtitles need speech-to-text. Instead of the OpenAI Whisper API you can run
Qwen3-ASR-1.7B locally on an NVIDIA GPU inside WSL:

```bash
# one-time: creates ~/bilispeed-asr (own venv + model copy, ~10 GB)
wsl -e bash asr_server/setup_wsl.sh
```

`start.bat` then starts the service automatically (port 9120). The model loads on the first
transcription and is unloaded after 2 idle minutes, so the GPU is free otherwise.
`ASR_BACKEND=auto` (default) uses it when it is running and falls back to OpenAI otherwise.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main page |
| `/notes` | GET | Notes editor page |
| `/api/summarize` | POST | Stream video summary (SSE); `{url, force?}` — cached unless `force` |
| `/api/history` | GET | List saved summaries |
| `/api/session/{id}` | GET / DELETE | Load or delete a saved summary + chat |
| `/api/transcript/{id}` | GET | Get raw transcript |
| `/api/chat` | POST | Chat about video content (SSE stream) |
| `/api/jobs` | POST / GET / DELETE | Background queue: add `{urls: [...]}`, list, clear finished |
| `/api/jobs/{id}` | DELETE | Cancel an active job or remove a finished one |

## How It Works

1. **Subtitle Extraction** — yt-dlp tries to fetch existing subtitles from the video platform
2. **Fallback Transcription** — If no subtitles exist, downloads the lowest-bitrate audio and sends it to Whisper API (auto-chunks files >24MB)
3. **AI Summary** — Streams the transcript to an LLM with instructions to produce a timestamped summary
4. **Interactive Chat** — Creates a session with the transcript as context for follow-up Q&A

## License

MIT
