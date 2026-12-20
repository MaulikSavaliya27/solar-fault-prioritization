# CPU web server. Put the trained weights in models/ first: python -m solar_fault.pipeline runs models
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 app
WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-web.txt
COPY configs configs
COPY solar_fault solar_fault
COPY webapp webapp
COPY models models
USER app
ENV YOLO_CONFIG_DIR=/tmp MODELS_DIR=models
# example photos are not in the image: mount a folder with examples.json at /app/runs/examples to show them
EXPOSE 7860
CMD ["uvicorn", "webapp.app:app", "--host", "0.0.0.0", "--port", "7860"]
