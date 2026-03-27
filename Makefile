.PHONY: dev dev-backend dev-frontend docker-up docker-down install

# Development
dev:
	@echo "Starting backend and frontend..."
	make dev-backend & make dev-frontend

dev-backend:
	cd backend && uvicorn app.main:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

# Installation
install:
	cd backend && pip install -r requirements.txt
	cd frontend && npm install

# Docker
docker-up:
	docker-compose up --build -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

# Database
db-reset:
	cd backend && rm -f data/app.db && echo "Database reset."
