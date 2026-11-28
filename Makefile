.PHONY: install train evaluate test lint docker-build clean
install:
	python -m pip install -r requirements-dev.txt
train:
	python -m src.train
evaluate:
	python -m src.evaluate
test:
	pytest
lint:
	ruff check .
docker-build:
	docker build -t mlops-classification-pipeline:local .
clean:
	rm -rf artifacts/* .pytest_cache .ruff_cache
