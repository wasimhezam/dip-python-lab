FROM python:3.11-slim

LABEL org.opencontainers.image.source="https://github.com/wasimhezam/dip-python-lab"
LABEL org.opencontainers.image.description="Clean-room Python laboratory for Master's Digital Image Processing (Gonzalez & Woods, 4e)."
LABEL org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml LICENSE README.md ATTRIBUTION.md ./
COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-v"]
