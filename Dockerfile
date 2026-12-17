FROM python:3.12-slim-bookworm
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN --mount=from=ghcr.io/astral-sh/uv:0.9.28,source=/uv,target=/bin/uv \
    apt-get update && apt-get install -y --no-install-recommends gcc g++ libnuma1 libgomp1 libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/* && \
    uv pip install --system --no-cache 'vllm==0.33.0' && \
    find /usr/local/lib/python3.12/site-packages -type f -name '*.pyc' -delete
WORKDIR /app
COPY boot.py /app/boot.py
ENTRYPOINT ["python", "-u", "/app/boot.py"]
