FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.2 requests==2.32.5 tzdata==2025.2 Flask==3.1.2 gunicorn==23.0.0
COPY nas/*.py nas/
COPY scripts/elon_model.py scripts/download_elon_post_markets.py scripts/
COPY nas/templates/ nas/templates/
COPY nas/static/ nas/static/
CMD ["python", "-m", "nas.llm_worker"]
