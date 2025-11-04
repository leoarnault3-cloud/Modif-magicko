# CPU-only Dockerfile for backend with BeautyGAN + GFPGAN support (CPU mode).
# Note: building in Docker will install PyTorch CPU wheels which can be large.
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY backend /app

# Create storage dir
RUN mkdir -p /app/../storage /app/models
VOLUME ["/app/../storage", "/app/models"]

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]