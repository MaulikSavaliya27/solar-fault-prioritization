# For a Hugging Face Space of type Docker: this file, README.md and the models/ folder. The code comes from GitHub.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 app
WORKDIR /app
ADD https://github.com/MaulikSavaliya27/solar-fault-prioritization/archive/refs/heads/main.tar.gz /tmp/code.tar.gz
RUN tar -xzf /tmp/code.tar.gz --strip-components=1 && rm /tmp/code.tar.gz \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-web.txt
COPY models models
USER app
ENV YOLO_CONFIG_DIR=/tmp MODELS_DIR=models
EXPOSE 7860
CMD ["uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "7860"]
