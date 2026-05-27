FROM nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System dependencies: Python 3.12, CMake, Ninja, LAPACK
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
        cmake \
        ninja-build \
        liblapack-dev \
        libopenblas-dev \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Make python3.12 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

WORKDIR /app

# Copy source tree
COPY . /app/

# Install Python dependencies in a venv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install JAX with CUDA 12 support
RUN pip install --no-cache-dir --upgrade pip wheel setuptools

# Core runtime dependencies (CUDA JAX installed separately to allow cache layer reuse)
RUN pip install --no-cache-dir \
        "numpy>=1.26" \
        "pandas>=2.0" \
        "scipy>=1.12" \
        "plotly>=5.0" \
        "scikit-learn>=1.4" \
        "torch>=2.2+cu124" --extra-index-url https://download.pytorch.org/whl/cu124

RUN pip install --no-cache-dir "jax[cuda12]>=0.4.28"

# Build C++ extension (LedoitWolf, HighamPSD, CholeskyPinned via scikit-build-core)
RUN pip install --no-cache-dir scikit-build-core pybind11
RUN pip install --no-cache-dir -e ".[dev]"

# Smoke test — verifies C++ extension and Python package are importable
RUN python -c "import risk_engine; from risk_engine.kernels import corr_path_gen, batched_payoff, tail_risk_reduce; print('risk_engine', risk_engine.__version__, 'ok')"

# Default: run benchmark suite (override with docker run --entrypoint)
CMD ["python", "benchmarks/run_all.py"]
