FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    ADMIT_GUIDE_FEEDBACK=/app/var/feedback.jsonl \
    ADMIT_GUIDE_PROFILE_LOG=/app/var/profiles.jsonl

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data/processed ./data/processed
COPY models ./models
# Hugging Face Spaces runs the container as a non-root user: keep runtime logs writable.
RUN uv sync --frozen --no-dev \
 && mkdir -p /app/var && chmod 777 /app/var

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/api/health')"

CMD ["admit-guide"]
