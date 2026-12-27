# DeepGuard — Docker Deployment
# Multi-stage build for production

FROM python:3.10-slim

# System dependencies for OpenCV, psycopg2, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgl1 \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies (includes gunicorn + eventlet)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create required writable directories (supports non-root hosts like HF Spaces)
RUN mkdir -p uploads/evidence instance && chmod -R 777 uploads instance

ENV KERAS_HOME=/tmp/.keras \
    TF_ENABLE_ONEDNN_OPTS=0 \
    PYTHONUNBUFFERED=1

# Expose port (5001 default; override with PORT env var)
EXPOSE 5001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT:-5001}/api/health || exit 1

# Run with gunicorn + eventlet (required for Flask-SocketIO)
CMD gunicorn --worker-class eventlet -w 1 \
    --bind 0.0.0.0:${PORT:-5001} \
    --timeout 120 \
    --log-level info \
    wsgi:app
