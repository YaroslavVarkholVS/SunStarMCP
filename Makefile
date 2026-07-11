.PHONY: start-dev stop-dev logs restart status install

install:
	uv sync

start-dev:
	docker compose up -d
	@echo "Qdrant running at http://localhost:6333/dashboard"
	uv run mcp dev main.py

stop-dev:
	docker compose down

logs:
	docker compose logs -f qdrant

restart: stop-dev start-dev

status:
	docker compose ps