"""BiliSpeed local ASR service: Qwen3-ASR-1.7B with batched inference.

Runs inside WSL (see setup_wsl.sh / run_wsl.sh). BiliSpeed decodes audio to a
16 kHz mono WAV on Windows and passes its /mnt/c/... path here.

  GET  /health      -> {"ok": true, "loaded": bool, ...}
  POST /transcribe  {"path": "/mnt/c/.../audio.wav", "language": null}
                    -> NDJSON stream: {"progress": n, "total": m} ... then
                       {"segments": [{"start": sec, "text": "..."}], "secs": t}
                       or {"error": "..."}

The model is loaded on first use and unloaded after IDLE_UNLOAD_SEC so the GPU
is free for other work (e.g. a local LLM) between transcriptions.
"""
import gc
import json
import os
import threading
import time

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import split_audio_into_chunks

MODEL_DIR = os.environ.get(
    "BILISPEED_ASR_MODEL", os.path.expanduser("~/bilispeed-asr/models/Qwen3-ASR-1.7B")
)
PORT = int(os.environ.get("BILISPEED_ASR_PORT", "9120"))
CHUNK_SEC = float(os.environ.get("BILISPEED_ASR_CHUNK_SEC", "30"))     # ≤60 s avoids truncation
BATCH_SIZE = int(os.environ.get("BILISPEED_ASR_BATCH", "16"))
IDLE_UNLOAD_SEC = int(os.environ.get("BILISPEED_ASR_IDLE_UNLOAD", "120"))
SR = 16000

_model = None
_last_used = 0.0
_gpu_lock = threading.Lock()     # one transcription at a time; batching gives the parallelism
_model_lock = threading.Lock()


def _load():
    global _model
    with _model_lock:
        if _model is None:
            t0 = time.time()
            _model = Qwen3ASRModel.from_pretrained(
                MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0",
                max_inference_batch_size=-1,   # we batch ourselves
                max_new_tokens=512,
            )
            print(f"[asr] model loaded in {time.time() - t0:.1f}s", flush=True)
        return _model


def _unload():
    global _model
    with _model_lock:
        if _model is not None:
            _model = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[asr] model unloaded (idle)", flush=True)


def _idle_reaper():
    while True:
        time.sleep(15)
        if _model is not None and not _gpu_lock.locked() and time.time() - _last_used > IDLE_UNLOAD_SEC:
            _unload()


def _read_wav(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr} Hz")
    return wav


def _transcribe_batch(model, wavs: list, language):
    out = model.transcribe(audio=[(w, SR) for w in wavs], language=language)
    return [r.text.strip() for r in out]


def _run(path: str, language):
    """Generator of progress dicts, ending with the result."""
    global _last_used
    t0 = time.time()
    wav = _read_wav(path)
    chunks = split_audio_into_chunks(wav=wav, sr=SR, max_chunk_sec=CHUNK_SEC)
    # Skip silent chunks: the model tends to hallucinate on them
    work = [(w, off) for w, off in chunks if w.size and float(np.abs(w).max()) >= 0.01]
    total = len(work)
    yield {"progress": 0, "total": total}

    with _gpu_lock:
        model = _load()
        segments = []
        batch = BATCH_SIZE
        i = 0
        while i < total:
            items = work[i:i + batch]
            try:
                texts = _transcribe_batch(model, [w for w, _ in items], language)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                print(f"[asr] OOM, retrying with batch={batch}", flush=True)
                continue
            for (_, off), text in zip(items, texts):
                if text:
                    segments.append({"start": round(float(off), 2), "text": text})
            i += len(items)
            _last_used = time.time()
            yield {"progress": i, "total": total}

    dur = len(wav) / SR
    secs = time.time() - t0
    print(f"[asr] {dur:.0f}s audio in {secs:.1f}s ({dur / max(secs, 1e-6):.0f}x), {total} chunks", flush=True)
    yield {"segments": segments, "secs": round(secs, 2), "audio_secs": round(dur, 1)}


app = FastAPI()


class TranscribeRequest(BaseModel):
    path: str
    language: str | None = None


@app.get("/health")
def health():
    return {
        "ok": True, "engine": "qwen3-asr", "model": os.path.basename(MODEL_DIR),
        "loaded": _model is not None, "busy": _gpu_lock.locked(), "batch": BATCH_SIZE,
    }


@app.post("/transcribe")
def transcribe(req: TranscribeRequest):
    def gen():
        try:
            for item in _run(req.path, req.language):
                yield json.dumps(item, ensure_ascii=False) + "\n"
        except Exception as e:  # report instead of dropping the connection
            yield json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


if __name__ == "__main__":
    threading.Thread(target=_idle_reaper, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
