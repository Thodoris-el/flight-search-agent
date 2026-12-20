FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

COPY pyproject.toml ./
COPY api ./api
COPY services ./services
COPY flight_agents ./flight_agents
COPY scripts ./scripts
COPY docker ./docker
COPY docs ./docs
COPY evals ./evals
COPY tests ./tests

RUN useradd --create-home --shell /bin/sh app \
    && mkdir -p /cache/huggingface \
    && chown -R app:app /app /cache/huggingface

USER app

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
