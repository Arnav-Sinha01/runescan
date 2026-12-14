# RuneScan text-translation API. LM Studio (with the GPU) stays on the host; point LMSTUDIO_HOST at it.
#   docker build -t runescan-api .
#   docker run -p 127.0.0.1:8765:8765 -e LMSTUDIO_HOST=http://host.docker.internal:1234 runescan-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LMSTUDIO_HOST=http://host.docker.internal:1234

WORKDIR /app
RUN useradd --create-home --uid 10001 runescan

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY api.py translator_core.py ocr_backends.py mangalens_types.py ./
COPY ["AI Evals/evaluators.py", "AI Evals/config.py", "AI Evals/"]
RUN chown -R runescan /app
USER runescan

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4)"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8765"]
