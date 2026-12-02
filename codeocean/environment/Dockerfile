# hash:sha256 of the base image is pinned by Code Ocean at capsule creation
FROM registry.codeocean.com/codeocean/miniconda3:4.12.0-python3.9-ubuntu20.04
ARG DEBIAN_FRONTEND=noninteractive
RUN pip install --no-cache-dir numpy==2.5.3 pandas==3.0.5 scipy==1.18.1 scikit-learn==1.9.1 matplotlib==3.11.2 joblib
