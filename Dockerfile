# NVCC, headers and the CUDA runtime link files used by PyTorch extensions.
FROM nvidia/cuda:13.0.2-devel-ubuntu22.04@sha256:6b6617592b94e7dcc6ffbe6d00720eed27bc6e3b4f06b26b93b4070c31f57391 AS cuda-build-tools
RUN set -eu; cd /usr/local/cuda-13.0; \
    mkdir -p /sdk/lib64/stubs; \
    cp -a bin nvvm /sdk/; \
    cp -aL include /sdk/include; \
    cp -a lib64/libcudart.so* lib64/libcudart_static.a lib64/libcudadevrt.a /sdk/lib64/; \
    cp -L lib64/stubs/libcuda.so /sdk/lib64/stubs/; \
    mkdir -p /sdk/targets/x86_64-linux; \
    ln -s ../../include /sdk/targets/x86_64-linux/include; \
    ln -s ../../lib64 /sdk/targets/x86_64-linux/lib

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ libc6-dev ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY quantization/requirements.txt /tmp/n4la-requirements.txt
RUN python3.11 -m venv /opt/n4la-quick \
    && /opt/n4la-quick/bin/python -m pip install --no-cache-dir -r /tmp/n4la-requirements.txt \
    && /opt/n4la-quick/bin/python -m pip install --no-cache-dir math-verify==0.9.0 \
    && /opt/n4la-quick/bin/python -m pip check \
    && rm /tmp/n4la-requirements.txt

COPY --from=cuda-build-tools /sdk /usr/local/cuda-13.0
ENV CUDA_HOME=/usr/local/cuda-13.0 NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN printf '%s\n' '#include <cuda_runtime.h>' '__global__ void test() {}' 'int main() { test<<<1,1>>>(); return 0; }' >/tmp/check.cu \
    && "$CUDA_HOME/bin/nvcc" -arch=sm_100 /tmp/check.cu -o /tmp/check \
    && rm /tmp/check /tmp/check.cu

ARG VCS_REF
LABEL org.opencontainers.image.title="N4LA HPCA 2027 artifact" \
      org.opencontainers.image.source="https://github.com/snchanlee/n4la-ae" \
      org.opencontainers.image.revision="${VCS_REF}"

WORKDIR /artifact
COPY . .
RUN sha256sum -c --quiet MANIFEST.sha256 && install -d -m 1777 /artifact/results /hf

ENV PATH="/opt/n4la-quick/bin:/usr/local/cuda-13.0/bin:${PATH}" \
    HOME=/artifact/results \
    HF_HOME=/hf \
    HF_HUB_DISABLE_XET=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1

CMD ["./run.sh"]
