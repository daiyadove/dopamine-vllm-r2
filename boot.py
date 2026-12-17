"""Isolated cold-start benchmark. Read /timings for milestones, never production traffic."""
import time
start = time.monotonic()
import json
import concurrent.futures
import http.client
import http.server
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import boto3


stats = {"started": time.time() - (time.monotonic() - start)}
def mark(key):
    stats.setdefault(key, round(time.monotonic() - start, 3))

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/ping", "/timings"):
            return self.send_error(404)
        body = json.dumps(stats if self.path == "/timings" else {"status":"healthy"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def monitor(p):
    for line in p.stdout:
        for pattern, key in [
            ("Loading weights took", "weights_done"),
            ("Starting to load model", "weights_start"),
            ("Graph capturing finished", "graphs_done"),
            ("torch.compile takes", "compile_done"),
            ("init engine", "engine_done"),
        ]:
            if pattern in line:
                mark(key)

def run():
    stats["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    mark("fetch_start")
    dst = Path("/tmp/model")
    dst.mkdir(exist_ok=True)
    if os.getenv("SOURCE") == "volume":
        import shutil
        files = list(Path(os.environ["MODEL_DIR"]).iterdir())
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda f: shutil.copyfile(f, dst / f.name), files))
    else:
        s3 = boto3.client(
            "s3",
            endpoint_url=os.environ["R2_ENDPOINT"],
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
        bucket = os.environ["R2_BUCKET"]
        prefix = os.environ.get("R2_PREFIX", "run-v8-fp8/")
        if not prefix.endswith("/"):
            prefix += "/"



        objs = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for o in page.get("Contents", []):
                objs.append((o["Key"], o["Size"]))


        def dl(item):
            key, _ = item
            out = dst / key[len(prefix):]
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                s3.download_file(bucket, key, str(out))

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(dl, objs))

    mark("fetch_done")
    stats["bytes"] = sum(f.stat().st_size for f in dst.iterdir())
    assert stats["bytes"] == int(os.environ["EXPECTED_BYTES"])
    cmd = [
        "/usr/local/bin/vllm", "serve", str(dst),
        "--served-model-name", os.environ.get("SERVED_MODEL_NAME", "dopamine-27b"),
        "--dtype", "bfloat16",
        "--max-model-len", os.environ.get("MAX_MODEL_LEN", "16384"),
        "--gpu-memory-utilization", os.environ.get("GPU_MEM_UTIL", "0.92"),
        "--host", "127.0.0.1",
        "--port", "8001",
    ]

    mark("launch")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    threading.Thread(target=monitor, args=(p,), daemon=True).start()
    while p.poll() is None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2) as r:
                if r.status == 200:
                    break
        except OSError:
            pass
        time.sleep(.25)
    else:
        raise RuntimeError("engine exited")
    mark("healthy")
    payload = dict(model=os.environ["SERVED_MODEL_NAME"], messages=[dict(role="user",content="OKとだけ答えて")], max_tokens=4, stream=True)
    req = urllib.request.Request("http://127.0.0.1:8001/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        for line in r:
            if line.startswith(b"data: [DONE]"):
                break
            if line.startswith(b"data: ") and json.loads(line[6:])["choices"][0]["delta"].get("content"):
                mark("token")
    assert "token" in stats
    mark("done")

if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("0.0.0.0", int(os.getenv("PORT","8000"))), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run()
    except Exception as exc:
        stats["error"] = type(exc).__name__
    time.sleep(180)
