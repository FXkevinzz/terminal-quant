FROM node:20-alpine AS frontend-build

WORKDIR /frontend

COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci

COPY web/frontend/ ./
RUN npm run build:widgets

FROM python:3.11-slim AS backend

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -e .

# Copy application code
COPY app/ ./app/
COPY config/ ./config/
COPY docs/ ./docs/
COPY scripts/ ./scripts/
COPY web/index.html ./web/index.html
COPY --from=frontend-build /frontend/dist-islands/ ./web/frontend/dist-islands/

# Create data directories
RUN mkdir -p data/raw data/clean data/samples

EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
