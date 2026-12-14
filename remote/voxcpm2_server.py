"""VoxCPM2 (Clone Voice v3) chạy trên Colab, nói cùng giao thức với server OmniVoice / Drama-3.

    GET  /health      → {ok, engine:"voxcpm2", gpu, workers, sample_rate, async_jobs, ...}
    POST /voice       → {wav_b64, name, text} → {voice_id, seconds}
    POST /tts         → {text, voice_id, seed, instruct, async} → audio/wav
    POST /tts_batch   → {items:[{i,text}], voice_id, format, async} → zip (meta.json)
    GET  /job/<id>    → 202 khi còn chạy, xong thì trả đúng kết quả của route

Mọi POST (và /job) cần header ``X-API-Key``. Mã model ở `remote/voxcpm/` là bản chép từ app
LVC Voice (gốc OpenBMB, Apache-2.0) nên tiếng ra giống bản chạy trên máy.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import queue
import re
import secrets
import sys
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Dùng lại mấy hàm mã hoá âm thanh / dò GPU đã chạy ổn ở server Drama-3.
from drama3_server import (  # noqa: E402
    FORMATS,
    _sf,
    decode_wav_bytes,
    encode_audio,
    gpu_info,
    pick_voice_audio,
    wav_bytes,
)

SAMPLE_RATE = 48_000
_REF_SAMPLE_RATE = 16_000
_REF_MAX_SECONDS = 15.0
_REF_CUT_SECONDS = 12.0
MIN_REF_SECONDS = 1.0

SEGMENT_CHARS = 300  # một lượt đọc của model
MAX_TEXT_CHARS = 8000  # một request / một item
MAX_VOICES = 32

REPO_ID = "openbmb/VoxCPM2"
#: Ghim đúng bản app đang dùng để file và `voxcpm/assets` khớp nhau.
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
MODEL_FILES = ("model.safetensors", "audiovae.pth")


# ── Chữ ─────────────────────────────────────────────────────────────────────


def clean_text(text: str) -> str:
    """Bỏ thẻ của engine khác; ngoặc tròn ĐẦU câu là lời chỉ đạo giọng nên đổi thành chữ thường."""
    t = re.sub(r"<\|.*?\|>", "", text or "")
    t = re.sub(r"\[[^\[\]\n]*\]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^\(([^()]*)\)\s*(?=\S)", lambda m: f"{m[1].strip()}, " if m[1].strip() else "", t)
    return re.sub(r"^\(\s*", "", t)


def model_text(text: str, instruct: str | None) -> str:
    """Chỉ đạo giọng của VoxCPM2: ``(chỉ đạo)chữ`` — không có khoảng trắng sau ngoặc."""
    note = re.sub(r"<\|.*?\|>", "", instruct or "")
    note = re.sub(r"[()\[\]<>|]", "", note)
    note = re.sub(r"\s+", " ", note).strip()[:200]
    return f"({note}){text}" if note else text


def split_segments(text: str, max_chars: int = SEGMENT_CHARS) -> list[str]:
    """Cắt theo dòng, rồi theo câu, hết cách mới cắt ở khoảng trắng."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = clean_text(line)
        if not line:
            continue
        buf = ""
        for s in re.split(r"(?<=[.!?…。！？])\s+", line):
            while len(s) > max_chars:
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > max_chars // 2 else max_chars
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(s[:cut].strip())
                s = s[cut:].strip()
            if not buf:
                buf = s
            elif len(buf) + 1 + len(s) <= max_chars:
                buf = f"{buf} {s}"
            else:
                out.append(buf)
                buf = s
        if buf:
            out.append(buf)
    return out


# ── Âm thanh ────────────────────────────────────────────────────────────────


def prepare_reference(x: np.ndarray, sr: int) -> np.ndarray:
    """Giọng mẫu → 16 kHz mono; dài quá thì cắt ở chỗ lặng gần mốc 12 giây (y như app)."""
    if sr != _REF_SAMPLE_RATE:
        try:
            import soxr

            x = soxr.resample(x, sr, _REF_SAMPLE_RATE)
        except ImportError:
            import librosa

            x = librosa.resample(x, orig_sr=sr, target_sr=_REF_SAMPLE_RATE)
    x = np.ascontiguousarray(x, dtype=np.float32)
    sr = _REF_SAMPLE_RATE
    if len(x) < int(sr * MIN_REF_SECONDS):
        raise ValueError(f"Giọng mẫu quá ngắn ({len(x) / sr:.2f}s), cần ít nhất {MIN_REF_SECONDS:.0f}s")
    if len(x) <= _REF_MAX_SECONDS * sr:
        return x
    frame = sr // 20
    lo, hi = int((_REF_CUT_SECONDS - 3) * sr), int((_REF_CUT_SECONDS + 1) * sr)
    energy = [float(np.abs(x[i:i + frame]).mean()) for i in range(lo, hi, frame)]
    return x[: lo + int(np.argmin(energy)) * frame + frame // 2]


def edge_fade(wav: np.ndarray, ms: float = 12.0) -> np.ndarray:
    n = min(int(SAMPLE_RATE * ms / 1000), wav.size // 4)
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        wav = wav.copy()
        wav[:n] *= ramp
        wav[-n:] *= ramp[::-1]
    return wav


# ── Engine ──────────────────────────────────────────────────────────────────


def find_model_dir(models_dir: Path) -> Path:
    """Thư mục đã có đủ hai file thì dùng, không thì tải từ Hugging Face."""
    if all((models_dir / f).is_file() for f in MODEL_FILES):
        return models_dir
    from huggingface_hub import snapshot_download

    print(f"[vox] Tải {REPO_ID} (~5 GB) vào {models_dir} ...", flush=True)
    snapshot_download(REPO_ID, revision=REVISION, local_dir=str(models_dir),
                      allow_patterns=list(MODEL_FILES))
    return models_dir


class VoxEngine:
    def __init__(self, model_dir: Path, dtype: str = "auto"):
        import torch

        from voxcpm.model import VoxCPM2Model

        if not torch.cuda.is_available():
            raise SystemExit("Không thấy GPU. Colab: Runtime → Change runtime type → T4 GPU.")
        if dtype == "auto":
            # T4 (compute 7.x) không có nhân tensor cho bfloat16; float32 ~9 GB vẫn vừa 15 GB.
            dtype = "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float32"
        self.dtype = dtype
        self.torch = torch
        t0 = time.monotonic()
        print(f"[vox] Nạp model ({dtype}) ...", flush=True)
        self.model = VoxCPM2Model.from_local(model_dir, "cuda", getattr(torch, dtype))
        print(f"[vox] Nạp xong sau {time.monotonic() - t0:.1f}s", flush=True)

    def encode_reference(self, wav16k: np.ndarray):
        return self.model.encode_reference(self.torch.from_numpy(wav16k))

    def speak(self, text: str, ref, seed: int) -> np.ndarray:
        torch = self.torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        try:
            wav = self.model.generate(text, ref)
        except torch.cuda.OutOfMemoryError as exc:
            exc.__traceback__ = None
            torch.cuda.empty_cache()
            raise RuntimeError("Hết VRAM khi đọc đoạn này. Chia đoạn ngắn hơn rồi thử lại.") from None
        return edge_fade(wav.numpy().astype(np.float32))


@dataclass
class Job:
    text: str
    voice_id: str | None
    instruct: str | None
    seed: int
    done: threading.Event = field(default_factory=threading.Event)
    audio: np.ndarray | None = None
    error: str | None = None
    wall: float = 0.0
    queued_at: float = field(default_factory=time.perf_counter)
    started_at: float = 0.0


class Pool:
    """Một luồng đọc duy nhất: model dùng chung bộ nhớ KV nên không đọc song song được."""

    def __init__(self, engine):
        self.engine = engine
        self.q: queue.Queue[Job] = queue.Queue()
        self.voices: dict[str, tuple[str, object]] = {}
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.busy = self.served = self.failed = 0
        self.audio_sec = self.synth_sec = 0.0
        self.started = time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def add_voice(self, name: str, wav16k: np.ndarray) -> str:
        vid = hashlib.sha1(wav16k.tobytes()).hexdigest()[:12]
        with self.lock:
            known = vid in self.voices
        if not known:
            with self.engine_lock:
                ref = self.engine.encode_reference(wav16k)
            with self.lock:
                while len(self.voices) >= MAX_VOICES:
                    self.voices.pop(next(iter(self.voices)))
                self.voices[vid] = (name, ref)
            print(f"[vox] Đăng ký giọng '{name}' -> {vid}", flush=True)
        return vid

    def submit(self, job: Job) -> None:
        self.q.put(job)

    def _speak_all(self, job: Job) -> np.ndarray:
        ref = None
        if job.voice_id:
            with self.lock:
                entry = self.voices.get(job.voice_id)
            if entry is None:
                raise KeyError(f"voice_id khong ton tai: {job.voice_id}")
            ref = entry[1]
        segments = split_segments(job.text)
        if not segments:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(int(SAMPLE_RATE * 0.25), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for i, seg in enumerate(segments):
            if i:
                pieces.append(gap)
            with self.engine_lock:
                pieces.append(self.engine.speak(model_text(seg, job.instruct), ref, job.seed))
        return np.concatenate(pieces)

    def _run(self) -> None:
        while True:
            job = self.q.get()
            with self.lock:
                self.busy += 1
            job.started_at = time.perf_counter()
            try:
                job.audio = self._speak_all(job)
                job.wall = time.perf_counter() - job.started_at
                with self.lock:
                    self.served += 1
                    self.audio_sec += len(job.audio) / SAMPLE_RATE
                    self.synth_sec += job.wall
                print(f"[vox] đọc {len(job.text)} ký tự → {len(job.audio) / SAMPLE_RATE:.1f}s tiếng "
                      f"trong {job.wall:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                job.error = f"{type(e).__name__}: {e}"
                print(f"[vox] lỗi: {job.error}", flush=True)
                with self.lock:
                    self.failed += 1
            finally:
                with self.lock:
                    self.busy -= 1
                job.done.set()

    def stats(self) -> dict:
        with self.lock:
            return {
                "engine": "voxcpm2",
                "model": "VoxCPM2",
                "dtype": getattr(self.engine, "dtype", None),
                "sample_rate": SAMPLE_RATE,
                "workers": 1,
                "busy": self.busy,
                "queued": self.q.qsize(),
                "served": self.served,
                "failed": self.failed,
                "audio_sec": round(self.audio_sec, 1),
                "synth_sec": round(self.synth_sec, 1),
                "xrt_aggregate": round(self.audio_sec / self.synth_sec, 2) if self.synth_sec else None,
                "uptime_sec": round(time.time() - self.started),
                "voices": {k: v[0] for k, v in self.voices.items()},
                "backend": "CUDA",
                "formats": sorted(FORMATS) if _sf else ["wav"],
            }


POOL: Pool | None = None
API_KEY = ""


# ── Việc chạy nền: đường hầm Cloudflare cắt request quá ~100 giây ───────────

ASYNC_JOBS: dict[str, dict] = {}
ASYNC_LOCK = threading.Lock()
ASYNC_KEEP_SEC = 1800.0


def _run_async(job_id: str, route: str, body: dict) -> None:
    try:
        code, ctype, blob = run_route(route, body)
    except Exception as e:  # noqa: BLE001
        code, ctype = 500, "application/json"
        blob = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False).encode("utf-8")
    with ASYNC_LOCK:
        ASYNC_JOBS[job_id].update(result=(code, ctype, blob), finished=time.time())
    print(f"[vox] job {job_id} xong (HTTP {code}, {len(blob)} byte)", flush=True)


def _err(code: int, **body) -> tuple[int, str, bytes]:
    return code, "application/json", json.dumps(body, ensure_ascii=False).encode("utf-8")


def _job_of(d: dict, text: str, instruct) -> Job:
    return Job(text=text, voice_id=d.get("voice_id"), instruct=instruct, seed=int(d.get("seed", 42)))


def run_route(route: str, d: dict) -> tuple[int, str, bytes]:
    """Xử lý một POST, trả (mã HTTP, content-type, nội dung). Dùng cho cả đồng bộ lẫn chạy nền."""
    assert POOL is not None
    if route == "/voice":
        b64 = pick_voice_audio(d)
        if b64 is None:
            return _err(400, error="thieu 'wav_b64' (wav base64)", received_keys=sorted(d))
        x, sr = decode_wav_bytes(base64.b64decode(b64))
        wav16k = prepare_reference(x, sr)
        # VoxCPM2 chỉ "nghe mẫu rồi đọc", không cần lời của mẫu (text bị bỏ qua).
        vid = POOL.add_voice(d.get("name", "voice"), wav16k)
        return 200, "application/json", json.dumps(
            {"voice_id": vid, "seconds": round(len(wav16k) / _REF_SAMPLE_RATE, 2)}).encode("utf-8")

    if route == "/tts":
        text = d.get("text") or ""
        if not text:
            return _err(400, error="thieu 'text'")
        if len(text) > MAX_TEXT_CHARS:
            return _err(413, error="text qua dai", max_chars=MAX_TEXT_CHARS, got_chars=len(text))
        job = _job_of(d, text, d.get("instruct"))
        POOL.submit(job)
        if not job.done.wait(timeout=float(d.get("timeout", 900))):
            return _err(504, error="qua han cho")
        if job.error:
            return _err(500, error=job.error)
        return 200, "audio/wav", wav_bytes(job.audio, sr=SAMPLE_RATE)

    if route == "/tts_batch":
        items = d.get("items") or []
        if not items:
            return _err(400, error="thieu 'items'")
        toolong = [(it.get("i"), len(it.get("text", ""))) for it in items
                   if len(it.get("text", "")) > MAX_TEXT_CHARS]
        if toolong:
            return _err(413, error="co item text qua dai", max_chars=MAX_TEXT_CHARS, too_long=toolong)
        fmt = (d.get("format") or "wav").lower()
        jobs = [(it.get("i"), _job_of(d, it.get("text", ""), it.get("instruct") or d.get("instruct")))
                for it in items]
        for _, j in jobs:
            POOL.submit(j)
        deadline = time.time() + float(d.get("timeout", 1800))
        meta = {"format": fmt, "sample_rate": SAMPLE_RATE, "items": []}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for idx, j in jobs:
                if not j.done.wait(timeout=max(1.0, deadline - time.time())):
                    return _err(504, error=f"qua han cho o item {idx}")
                if j.error:
                    meta["items"].append({"i": idx, "error": j.error})
                    continue
                blob, ext = encode_audio(j.audio, fmt, sr=SAMPLE_RATE)
                z.writestr(f"{idx}.{ext}", blob)
                meta["items"].append({"i": idx, "file": f"{idx}.{ext}", "synth": round(j.wall, 3),
                                      "audio": round(len(j.audio) / SAMPLE_RATE, 3)})
            z.writestr("meta.json", json.dumps(meta, ensure_ascii=False))
        return 200, "application/zip", buf.getvalue()

    return _err(404, error="khong co route nay")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "voxcpm2-remote/1"

    def log_message(self, fmt, *args):
        code = str(args[1]) if len(args) > 1 else ""
        if not code.startswith("2"):
            sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _auth(self) -> bool:
        if not API_KEY or self.headers.get("X-API-Key") == API_KEY:
            return True
        self._json(401, {"error": "thieu hoac sai X-API-Key"})
        return False

    def do_OPTIONS(self):  # noqa: N802
        self._send(204, b"", "text/plain")

    def do_GET(self):  # noqa: N802
        assert POOL is not None
        route = self.path.split("?")[0].rstrip("/")
        if route == "/health":
            self._json(200, {"ok": True, "gpu": gpu_info(), "async_jobs": True, **POOL.stats()})
        elif route.startswith("/job/"):
            if not self._auth():
                return
            with ASYNC_LOCK:
                job = ASYNC_JOBS.get(route[len("/job/"):])
            if job is None:
                self._json(410, {"error": "khong co job nay (server khoi dong lai hoac qua han)"})
            elif job["result"] is None:
                self._json(202, {"status": "running", "elapsed": round(time.time() - job["started"], 1)})
            else:
                code, ctype, blob = job["result"]
                self._send(code, blob, ctype)
        else:
            self._json(404, {"error": "khong co route nay"})

    def do_POST(self):  # noqa: N802
        # Đọc hết body TRƯỚC khi từ chối, không thì kết nối keep-alive bị lệch.
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self._auth():
            return
        route = self.path.split("?")[0].rstrip("/")
        try:
            d = json.loads(raw or b"{}")
            if route in ("/tts", "/tts_batch") and d.pop("async", False):
                now = time.time()
                job_id = uuid.uuid4().hex[:12]
                with ASYNC_LOCK:
                    for old in [k for k, v in ASYNC_JOBS.items()
                                if v["finished"] and now - v["finished"] > ASYNC_KEEP_SEC]:
                        ASYNC_JOBS.pop(old)
                    ASYNC_JOBS[job_id] = {"started": now, "finished": 0.0, "result": None}
                threading.Thread(target=_run_async, args=(job_id, route, d), daemon=True).start()
                self._json(202, {"job_id": job_id})
                return
            code, ctype, blob = run_route(route, d)
            self._send(code, blob, ctype)
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main() -> None:
    global POOL, API_KEY
    default_models = "/content/voxcpm2_models" if sys.platform.startswith("linux") else str(
        Path(__file__).resolve().parent.parent / "voxcpm2_models")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--key", default=None, help="API key; bỏ trống sẽ tự sinh")
    ap.add_argument("--models-dir", default=default_models)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    args = ap.parse_args()

    API_KEY = args.key or os.environ.get("VOX_API_KEY") or secrets.token_urlsafe(12)
    POOL = Pool(VoxEngine(find_model_dir(Path(args.models_dir).resolve()), args.dtype))

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print("=" * 66, flush=True)
    print(f"  VoxCPM2 Server sẵn sàng  http://{args.host}:{args.port}", flush=True)
    print(f"  dtype                    {POOL.engine.dtype}", flush=True)
    print(f"  API key                  {API_KEY}", flush=True)
    print("=" * 66, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] dừng.", flush=True)


if __name__ == "__main__":
    main()
