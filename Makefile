.PHONY: install train test lint fmt run docker-build docker-run clean

install:
	pip install -r requirements-dev.txt

train:
	python train_model.py

lint:
	ruff check .

fmt:
	ruff format .
	ruff check --fix .

test:
	pytest --cov=app --cov-report=term-missing

run: train
	gunicorn -w 2 --bind 0.0.0.0:8000 wsgi:application

docker-build:
	docker build -t ml-cicd-pipeline:local .

docker-run:
	docker run --rm -p 8000:8000 ml-cicd-pipeline:local

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov coverage.xml
	rm -f models/model.joblib models/metrics.json
	find . -type d -name __pycache__ -exec rm -rf {} +
