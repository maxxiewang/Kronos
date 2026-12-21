FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
WORKDIR /app
COPY nas/requirements.txt /tmp/kronos-requirements.txt
RUN pip install --no-cache-dir 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/kronos-requirements.txt
COPY LICENSE .
COPY model/*.py model/
COPY scripts/*.py scripts/
COPY nas/*.py nas/
COPY nas/seed.json nas/seed.json
COPY nas/templates/ nas/templates/
COPY nas/static/ nas/static/
LABEL org.opencontainers.image.source="https://github.com/maxxiewang/Kronos" \
      org.opencontainers.image.description="Kronos CPU inference and paper-trading status dashboard"
CMD ["python", "-m", "nas.worker"]
