"""One-time publisher for a compressed, checksum-pinned Python runtime on RunPod."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

state = {"ready": False}

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/ping", "/timings"):
            return self.send_error(404)
        body = json.dumps(state).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def publish():
    root = Path("/runpod-volume")
    if not os.path.ismount(root) or shutil.disk_usage(root).free < 7_000_000_000:
        raise RuntimeError("mount or free space check failed")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "runtime.tar.zst"
        subprocess.run(["tar", "-C", "/usr/local", "-I", "zstd -T4 -1", "-cf",
                        str(archive), "bin/vllm", "lib/python3.12/site-packages"], check=True)
        with archive.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        target = root / (digest + ".tar.zst")
        archive.replace(target)
        state.update(ready=True, digest=digest, size=target.stat().st_size)

if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT", "8000"))), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        publish()
    except Exception as exc:
        state["error"] = str(exc)[:180]
    threading.Event().wait(180)
