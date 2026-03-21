# BiliSpeed

A web app that summarizes Bilibili and YouTube videos using AI. Paste a video URL, get a timestamped summary, and chat with the AI about the video content.

## Features

- **Video Summarization** — Paste a Bilibili or YouTube URL and get an AI-generated summary with clickable timestamps
- **Multi-source Subtitles** — Automatically extracts subtitles (SRT, VTT, JSON3, Bilibili JSON) or falls back to Whisper speech-to-text
- **Streaming Output** — Real-time SSE streaming shows the summary as it's being generated
- **Embedded Player** — Watch the video side-by-side with the summary; click any timestamp to jump to that moment
- **Chat with Context** — Ask follow-up questions about the video content with full transcript context
- **View Transcript** — Toggle the raw transcript with timestamps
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

# Run the server
python main.py
```

Open http://localhost:8000 in your browser.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Main page |
| `/notes` | GET | Notes editor page |
| `/api/summarize` | POST | Stream video summary (SSE) |
| `/api/transcript/{id}` | GET | Get raw transcript |
| `/api/chat` | POST | Chat about video content |

## How It Works

1. **Subtitle Extraction** — yt-dlp tries to fetch existing subtitles from the video platform
2. **Fallback Transcription** — If no subtitles exist, downloads the lowest-bitrate audio and sends it to Whisper API (auto-chunks files >24MB)
3. **AI Summary** — Streams the transcript to an LLM with instructions to produce a timestamped summary
4. **Interactive Chat** — Creates a session with the transcript as context for follow-up Q&A

## License

MIT
