# Shared execution image for agent-generated code, with the proposal's model families.
# Build once (same command on macOS, Linux, and Windows with Docker Desktop):
#   docker build -f docker/ml.Dockerfile -t forecast-ml:2026.11 .
# Then set image = "forecast-ml:2026.11" in [execution]. Both conditions of a comparison
# must use the same image; the runtime records its resolved image ID in run.json.
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pinned so every rebuild gives the same environment.
RUN pip install --no-cache-dir \
    numpy==2.2.6 \
    scipy==1.15.3 \
    pandas==2.2.3 \
    scikit-learn==1.6.1 \
    statsmodels==0.14.4 \
    lightgbm==4.6.0
