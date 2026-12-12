# The Stage 19 Results Explorer: stored results only (no model, no key, no held-out text).
#   docker build -t s19-explorer .
#   docker run --rm -p 18519:8501 s19-explorer     then open http://localhost:18519
# The experiment itself (training, the local model, the API runs) is not in this image: see the README.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY explorer/requirements.txt explorer/requirements.txt
RUN pip install -r explorer/requirements.txt

COPY src/s19/__init__.py src/s19/explorer.py src/s19/
COPY explorer/ explorer/
COPY docs/verification-log.md docs/verification-log.md
COPY results/ results/

RUN useradd --create-home app
USER app
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"
CMD ["python", "-m", "streamlit", "run", "explorer/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
