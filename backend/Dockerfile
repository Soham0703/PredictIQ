# syntax=docker/dockerfile:1
FROM python:3.11-slim

WORKDIR /app

# Install system build dependencies for C extensions and PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy source code, datasets, and saved models
COPY backend /app/backend

ENV PYTHONPATH=/app
ENV MPLCONFIGDIR=/tmp/matplotlib
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
