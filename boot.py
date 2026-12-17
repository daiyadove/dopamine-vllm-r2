#!/usr/bin/env python3
"""RunPod Serverless Load-Balancing wrapper for vLLM + Cloudflare R2.
- Implements /ping on PORT (204 while downloading/booting, 200 when vLLM :8001 is ready)
- Reverse-proxies /v1/* (including SSE streaming) to local vLLM on 127.0.0.1:8001
- Stages model from the attached volume in parallel on startup
"""
import concurrent.futures
import hashlib
import json
import tempfile
import http.client
import http.server
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


START = time.time()
TIMES = {"started": START}


class ProxyH(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _check_vllm(self):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2) as r:
                if r.status == 200:
                    TIMES.setdefault("healthy", time.time() - START)
                    return True
        except Exception:
            pass
        return False

    def _proxy(self, method):
        if self.path == "/timings" and os.getenv("BENCHMARK") == "1":
            body = json.dumps(TIMES).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/ping":
            if self._check_vllm():
                body = b'{"status":"healthy"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
            return

        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n) if n > 0 else None
        conn = http.client.HTTPConnection("127.0.0.1", 8001, timeout=300)
        hdrs = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in ("host", "connection", "transfer-encoding")
        }
        try:
            conn.request(method, self.path, body=body, headers=hdrs)
            resp = conn.getresponse()
            self.send_response(resp.status)
            is_chunked = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("connection", "keep-alive"):
                    continue
                if kl == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                self.send_header(k, v)
            self.end_headers()
            while True:
                chunk = resp.read1(4096)
                if not chunk:
                    break
                if is_chunked:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if is_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except Exception as e:
            err = f'{{"error":{str(e)!r}}}'.encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
        finally:
            conn.close()

    def do_GET(self):
        self._proxy("GET")

    def do_POST(self):
        self._proxy("POST")


def install_runtime():
    digest = os.environ["RUNTIME_SHA256"]
    if len(digest) != 64 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid runtime digest")
    src = Path("/runpod-volume") / (digest + ".tar.zst")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "runtime.tar.zst"
        hasher = hashlib.sha256()
        with src.open("rb") as reader, archive.open("wb") as writer:
            while block := reader.read(4 << 20):
                hasher.update(block)
                writer.write(block)
        if hasher.hexdigest() != digest:
            raise ValueError("Runtime integrity check failed")
        TIMES["archive"] = time.time() - START
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", "/usr/local"], check=True)
    TIMES["runtime"] = time.time() - START


def main():
    port = int(os.environ.get("PORT", "8000"))
    threading.Thread(
        target=lambda: http.server.ThreadingHTTPServer(("0.0.0.0", port), ProxyH).serve_forever(),
        daemon=True,
    ).start()
    print(f"[BOOT] Proxy listening on :{port} (/ping -> 204 until vLLM :8001 ready)", flush=True)

    t0 = time.time()
    # Stage shards concurrently on local disk to avoid random reads over NFS.
    source = Path(os.environ["MODEL_DIR"])
    dst = Path("/tmp/local-model")
    dst.mkdir(exist_ok=True)
    files = [p for p in source.iterdir() if p.is_file() and not p.is_symlink()]
    def stage(part):
        p, start, length = part
        with p.open("rb") as src, (dst / p.name).open("r+b") as target:
            src.seek(start)
            target.seek(start)
            while length:
                block = src.read(min(length, 4 << 20))
                if not block:
                    raise IOError("Truncated model shard")
                target.write(block)
                length -= len(block)

    parts = []
    chunk = 128 << 20
    for p in files:
        size = p.stat().st_size
        with (dst / p.name).open("wb") as f:
            f.truncate(size)
        parts.extend((p, i, min(chunk, size - i)) for i in range(0, size, chunk))
    with concurrent.futures.ThreadPoolExecutor(max_workers=25) as pool:
        runtime = pool.submit(install_runtime)
        list(pool.map(stage, parts))
        TIMES["model"] = time.time() - START
        if sum(f.stat().st_size for f in dst.iterdir()) != int(os.environ["EXPECTED_BYTES"]):
            raise ValueError("Incomplete model copy")
        runtime.result()
    print(f"[BOOT] Staged {len(files)} files in {time.time()-t0:.1f}s", flush=True)

    cmd = [
        "/usr/local/bin/vllm", "serve", str(dst),
        "--served-model-name", os.environ.get("SERVED_MODEL_NAME", "dopamine-27b"),
        "--dtype", "bfloat16",
        "--max-model-len", os.environ.get("MAX_MODEL_LEN", "16384"),
        "--gpu-memory-utilization", os.environ.get("GPU_MEM_UTIL", "0.92"),
        "--host", "127.0.0.1",
        "--port", "8001",
    ]
    if os.getenv("TEXT_ONLY") == "1":
        cmd.extend(["--language-model-only", "--max-num-seqs", "16",
                    "--max-num-batched-tokens", "4096"])
    if os.getenv("FAST_START", "1") == "1":
        cmd.append("--enforce-eager")
    print("[VLLM] Launching:", " ".join(cmd), flush=True)
    TIMES["launch"] = time.time() - START
    p = subprocess.Popen(cmd)
    sys.exit(p.wait())


if __name__ == "__main__":
    main()
