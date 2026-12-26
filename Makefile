.PHONY: install install-frontend ingest-sample ingest-full run-backend run-frontend test eval optimize lint-frontend build-frontend

install:
	pip install -e ".[dev]"

install-frontend:
	npm --prefix frontend install

ingest-sample:
	python -m backend.scripts.ingest --mode SAMPLE

ingest-full:
	python -m backend.scripts.ingest --mode FULL

run-backend:
	python -m backend.run

run-frontend:
	npm --prefix frontend run dev

test:
	pytest backend/tests -v

eval:
	python -m backend.eval.evaluate

optimize:
	python -m backend.eval.optimize_ranking --n-trials 100 --seed 42

lint-frontend:
	npm --prefix frontend run lint

build-frontend:
	npm --prefix frontend run build
