# Small, reproducible image for the prediction API.
# It installs only the runtime deps (no notebook/test tools), trains the model so it is
# baked in, and serves it with uvicorn.

FROM python:3.13-slim

# uv: fast, reproducible installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Install dependencies (core only — extras like jupyter/lightgbm are skipped).
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY data/ ./data/
RUN uv sync --frozen

# Train the model so the image is self-contained.
RUN uv run python -m src.ml.train

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
