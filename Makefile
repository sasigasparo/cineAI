.PHONY: help data train test api frontend docker-train docker-up docker-down

help:
	@echo ""
	@echo "Movie Recommender — available commands:"
	@echo ""
	@echo "  LOCAL DEVELOPMENT"
	@echo "  make data       Generate sample data"
	@echo "  make train      Train the model"
	@echo "  make test       Run tests"
	@echo "  make api        Start the API (localhost:8000)"
	@echo "  make frontend   Start the Streamlit UI (localhost:8501)"
	@echo ""
	@echo "  DOCKER"
	@echo "  make docker-train  Train inside Docker"
	@echo "  make docker-up     Start API + Frontend"
	@echo "  make docker-down   Stop all containers"
	@echo ""

data:
	python data/generate_sample_data.py

train:
	python train.py

test:
	pytest tests/ -v

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

frontend:
	streamlit run frontend/app.py

docker-train:
	docker compose --profile train up train

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
