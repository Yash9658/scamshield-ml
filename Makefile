.PHONY: lint test api ui docker-up docker-down

lint:
	ruff check src eval app tests

test:
	pytest -v

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1

ui:
	streamlit run app/streamlit_app.py

docker-up:
	docker compose up --build

docker-down:
	docker compose down
