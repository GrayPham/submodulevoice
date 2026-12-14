"""Sinh notebook Colab cho server VoxCPM2 (Clone Voice v3).

    python remote/build_voxcpm2_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

from build_drama3_notebook import CELL_ENV, DEFAULT_REPO, code, md

OUT = Path(__file__).resolve().parent.parent / "colab" / "VoxCPM2_Server_Colab.ipynb"

INTRO = """\
# Clone Voice v3 (VoxCPM2) — Server GPU trên Colab

Chọn **Runtime → Change runtime type → T4 GPU**, rồi **Runtime → Run all**.

Ô 4 in ra **địa chỉ máy chủ** và **mã API**. Dán cả hai vào app LVC Voice
(Clone Voice v3 → «Colab GPU» → Kết nối). Địa chỉ đổi mỗi lần chạy lại notebook.

**Để ô 5 chạy suốt** và giữ tab Colab mở trong lúc dùng.
"""

CELL_SETUP = """\
# ── 2. Lấy mã server + cài thư viện ─────────────────────────────────────────
import subprocess
from pathlib import Path

REPO_URL = "%%REPO%%"
APP      = Path("/content/submodulevoice")
MOD_DIR  = Path("/content/voxcpm2_models")

def sh(cmd, cwd=None):
    print("$", cmd, flush=True)
    if subprocess.run(cmd, shell=True, cwd=cwd).returncode != 0:
        raise SystemExit(f"Thất bại: {cmd}")

if APP.exists():
    sh(f"git -C {APP} fetch --depth 1 origin master && git -C {APP} reset --hard origin/master")
else:
    sh(f"git clone --depth 1 -b master {REPO_URL} {APP}")

# torch, transformers, librosa, safetensors đã có sẵn trên Colab — không đụng tới.
sh("pip install -q einops soxr soundfile huggingface_hub")
"""

CELL_MODEL = """\
# ── 3. Tải model VoxCPM2 (~5 GB, có sẵn thì bỏ qua) ─────────────────────────
sh(f"python -c \\"import sys; sys.path.insert(0, 'remote'); from pathlib import Path; "
   f"from voxcpm2_server import find_model_dir; find_model_dir(Path('{MOD_DIR}'))\\"", cwd=str(APP))
"""

CELL_START = """\
#@title 4. Bật server + lấy địa chỉ, mã API { display-mode: "form" }
#@markdown `auto`: T4 dùng `float32`, card đời mới dùng `bfloat16`. Đọc chậm quá thì thử `float16`.
DTYPE = "auto"  #@param ["auto", "float32", "bfloat16", "float16"]

import json, os, re, secrets, subprocess, time, urllib.request
from pathlib import Path

PORT = 8771
APP = Path("/content/submodulevoice")
MOD_DIR = Path("/content/voxcpm2_models")
LOG = "/content/voxcpm2_server.log"
CF_LOG = "/content/cloudflared.log"
KEY_FILE = "/content/voxcpm2_api_key.txt"
if os.path.exists(KEY_FILE):
    API_KEY = open(KEY_FILE).read().strip()
else:
    API_KEY = secrets.token_urlsafe(12)
    open(KEY_FILE, "w").write(API_KEY)

def health(base=f"http://127.0.0.1:{PORT}", timeout=5):
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return json.load(r)
    except Exception:
        return None

def start_server():
    subprocess.run("pkill -f voxcpm2_server.py || true", shell=True)
    time.sleep(1)
    with open(LOG, "wb") as f:
        subprocess.Popen(
            ["python", "remote/voxcpm2_server.py", "--port", str(PORT), "--key", API_KEY,
             "--models-dir", str(MOD_DIR), "--dtype", DTYPE],
            stdout=f, stderr=subprocess.STDOUT, cwd=str(APP), start_new_session=True,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
        )

def start_tunnel():
    if not Path("/content/cloudflared").exists():
        subprocess.run("wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/"
                       "releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared",
                       shell=True, check=True)
    subprocess.run("pkill -f cloudflared || true", shell=True)
    time.sleep(1)
    subprocess.Popen(f"/content/cloudflared tunnel --url http://127.0.0.1:{PORT} "
                     f"--no-autoupdate > {CF_LOG} 2>&1", shell=True, start_new_session=True)
    for _ in range(40):
        time.sleep(2)
        m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", Path(CF_LOG).read_text(errors="replace"))
        if m:
            return m.group(0)
    print(Path(CF_LOG).read_text(errors="replace")[-3000:])
    raise SystemExit("Không lấy được địa chỉ đường hầm cloudflared")

def show(url):
    print("=" * 72)
    print("  DÁN VÀO APP LVC VOICE (Clone Voice v3 → Colab GPU)")
    print("=" * 72)
    print(f"  Địa chỉ máy chủ  {url}")
    print(f"  Mã API           {API_KEY}")
    print("=" * 72)

start_server()
log_pos = 0
for i in range(300):
    if health():
        break
    if os.path.exists(LOG):
        with open(LOG, "rb") as lf:
            lf.seek(log_pos)
            chunk = lf.read()
            log_pos = lf.tell()
        if chunk:
            print(chunk.decode("utf-8", "replace"), end="", flush=True)
    time.sleep(2)
else:
    print(open(LOG, encoding="utf-8", errors="replace").read()[-4000:])
    raise SystemExit("Server không lên sau 10 phút — xem log phía trên.")

URL = start_tunnel()
show(URL)
"""

CELL_WATCH = """\
# ── 5. Giữ phiên + hiện log (ĐỂ Ô NÀY CHẠY LIÊN TỤC) ────────────────────────
import time
from datetime import datetime

pos = os.path.getsize(LOG)
next_check = 0.0
while True:
    with open(LOG, "rb") as f:
        if os.path.getsize(LOG) < pos:
            pos = 0
        f.seek(pos)
        data = f.read()
        pos = f.tell()
    if data:
        print(data.decode("utf-8", "replace"), end="", flush=True)
    if time.time() >= next_check:
        next_check = time.time() + 60
        ts = datetime.now().strftime("%H:%M:%S")
        h = health(timeout=10)
        if h is None:
            print(f"[{ts}] SERVER CHẾT -> dựng lại...", flush=True)
            start_server()
            pos = 0
            next_check = time.time() + 90  # cho model nạp lại xong
            continue
        if subprocess.run("pgrep -f cloudflared", shell=True, capture_output=True).returncode != 0 \\
                or health(URL, 20) is None:
            print(f"[{ts}] ĐƯỜNG HẦM ĐỨT -> mở lại...", flush=True)
            URL = start_tunnel()
            show(URL)
        else:
            print(f"[{ts}] đang chạy | đã đọc {h['served']} đoạn | chờ {h['queued']} | lỗi {h['failed']}",
                  flush=True)
    time.sleep(5)
"""


def main() -> None:
    cells = [
        md(INTRO),
        code(CELL_ENV),
        code(CELL_SETUP.replace("%%REPO%%", DEFAULT_REPO)),
        code(CELL_MODEL),
        code(CELL_START),
        code(CELL_WATCH),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {OUT} ({len(cells)} ô)")


if __name__ == "__main__":
    main()
