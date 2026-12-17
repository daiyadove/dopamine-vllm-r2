FROM python:3.12-slim-bookworm
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_HOME=/usr/local/lib/python3.12/site-packages/nvidia/cu13 \
    VLLM_USE_FLASHINFER_SAMPLER=0
ENV PATH=$CUDA_HOME/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libnuma1 libgomp1 libgl1 libglib2.0-0 zstd && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY boot.py /app/boot.py
ENTRYPOINT ["python", "-u", "/app/boot.py"]
