FROM ghcr.io/daiyadove/dopamine-vllm-r2:fast-7dd44ef698303691902addffa096fe792c87a372
RUN apt-get update && apt-get install -y --no-install-recommends zstd && rm -rf /var/lib/apt/lists/*
COPY seed.py /app/seed.py
ENTRYPOINT ["python", "-u", "/app/seed.py"]
