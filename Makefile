.PHONY: install dev test e2e

install:
	cd backend && uv sync
	cd e2e && npm install

dev:
	cd backend && uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

test:
	cd backend && uv run pytest

e2e:
	cd e2e && npm test
