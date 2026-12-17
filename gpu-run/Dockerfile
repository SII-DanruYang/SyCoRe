FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
ARG SYCORE_CUDA=0
WORKDIR /app
COPY requirements.txt requirements-cuda.txt /app/
RUN python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --no-deps -r requirements.txt \
    && if [ "$SYCORE_CUDA" = 1 ]; then python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --no-deps -r requirements-cuda.txt; fi
COPY runner.py compare.py env.py experiment.py expected.json chromosome_holdout.py expected-chromosome-holdout.json /app/
COPY data/MANIFEST.tsv data/41467_2026_76979_MOESM4_ESM.xlsx /app/data/
COPY science /app/science
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/outputs
ENTRYPOINT ["python", "/app/runner.py"]
