# SPDX-License-Identifier: Apache-2.0
# Pure 4x Intel Gaudi2 Direct-SCAL Docker image for DeepSeek-V4.1-Flash.
ARG BASE_IMAGE=vault.habana.ai/gaudi-docker/1.22.1/ubuntu24.04/habanalabs/pytorch-installer-2.7.1:latest
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HCL_SUBMIT_THRESHOLD=0 \
    EP4_DIRECT_KV_OFFLOAD=0 \
    EP4_DIRECT_DECODE_RMW_MIN_R=6 \
    MODEL_DIR=/models/DeepSeek-V4.1-Flash \
    PACK_DIR=/packs \
    MODULES=0,1,2,3 \
    HOST=0.0.0.0 \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/gaudi2-dsv41

COPY requirements.txt requirements-packer.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY csrc/ ./csrc/
COPY python/ ./python/
COPY scripts/ ./scripts/
COPY tests/ ./tests/
COPY run.sh LICENSE ./
RUN chmod +x ./run.sh

# Pre-compile Gaudi2 TPC-C kernels, C++20 engine .so, and MME descriptors at build time.
RUN ./run.sh build

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/ready || exit 1

ENTRYPOINT ["./run.sh"]
CMD ["serve"]
