FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Tamil/English models: tessdata_best is clearly more accurate than the apt 'fast' models
ENV TESSDATA_DIR=/opt/tessdata
RUN mkdir -p /opt/tessdata && \
    for l in tam eng; do \
      curl -fsSL -o /opt/tessdata/$l.traineddata \
        https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/$l.traineddata ; \
    done

# CPU-only PyTorch (the default wheel pulls ~2 GB of CUDA libraries); model cache lives in /models
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
ENV HF_HOME=/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
