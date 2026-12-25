# Stage 1: Build React + Vite frontend
FROM node:20-slim AS frontend-builder
WORKDIR /build
COPY app/frontend/package.json app/frontend/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; else npm install --no-audit --no-fund; fi
COPY app/frontend/ ./
RUN npm run build

# Stage 2: Lightweight CPU-only Python runtime (Hugging Face Spaces, UID 1000, port 7860)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    FURFUND_DATA_DIR=/tmp/furfund_data

# Minimal OS runtime libraries for LightGBM (OpenMP) and OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

# Install CPU-only Python dependencies
COPY app/backend/requirements.txt ./app/backend/requirements.txt
RUN pip install --no-cache-dir -r ./app/backend/requirements.txt

# Copy backend code, bundled seed CSV/JSON, exported models, and built frontend dist
COPY --chown=user:user app/__init__.py ./app/__init__.py
COPY --chown=user:user app/backend ./app/backend
COPY --chown=user:user app/models ./app/models
COPY --chown=user:user --from=frontend-builder /build/dist ./app/frontend/dist

RUN mkdir -p /tmp/furfund_data && chown -R user:user /tmp/furfund_data

USER user

EXPOSE 7860

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
