FROM vllm/vllm-openai:v0.33.0

RUN /usr/bin/python3.12 -m pip install --no-cache-dir -q boto3

WORKDIR /app
COPY boot.py /app/boot.py

ENTRYPOINT ["/usr/bin/python3.12", "-u", "/app/boot.py"]
