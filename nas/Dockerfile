ARG RUNTIME_IMAGE=ghcr.io/maxxiewang/kronos@sha256:b717739b8e4ff17cc8bb7cc58e823f4454c093e6e29aefa9810461af4fb638df
FROM ${RUNTIME_IMAGE}

WORKDIR /app
# Isolate the optional execution SDK from the model/web dependency path.
RUN pip install --no-cache-dir --target /opt/predict predict-sdk==0.1.9 websockets==15.0.1 \
    && PYTHONPATH=/opt/predict python -c "from predict_sdk import OrderBuilder, OrderBuilderOptions, ChainId, BuildOrderInput, Side; from websockets.sync.client import connect"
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
