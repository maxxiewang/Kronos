ARG RUNTIME_IMAGE=ghcr.io/maxxiewang/kronos@sha256:64b74f63dd4e2cc622d5b77530138cafcb62850eab68982c9d462202376b772d
FROM ${RUNTIME_IMAGE}

WORKDIR /app
# The initial runtime is the previously published image. Clear only its bundled source.
RUN rm -rf /app/model /app/scripts /app/nas /app/LICENSE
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
