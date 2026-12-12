# Netra: one container serves the API and the web app on port 8040.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8.4 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/app ./app
COPY frontend /app/frontend
EXPOSE 8040
# Starts without any .env or API keys: the app then shows "API keys not set" plus the demo video.
# Hosts like Railway set PORT; docker compose / local default is 8040.
CMD ["sh", "-c", "uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8040}"]
