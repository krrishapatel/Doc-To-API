FROM python:3.12-slim

WORKDIR /app

# Tesseract does the OCR for scanned PDFs and image uploads.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir ".[ocr]"

COPY app/ app/

EXPOSE 8000

# Hosts like Render pass the port in $PORT; 8000 when run locally.
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
