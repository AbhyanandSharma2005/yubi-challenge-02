.PHONY: install test run docker-build docker-run clean

install:
	python -m pip install --no-cache-dir -e .

run:
	python -m src.cli --n-train 4000 --n-cal 1500 --n-test 1000 --seed 42 --output-dir artifacts
	pytest

test:
	pytest

docker-build:
	docker build -t yubi-challenge-02:latest .

docker-run:
	docker run --rm yubi-challenge-02:latest

clean:
	rm -rf artifacts/*.json artifacts/*.csv .pytest_cache __pycache__