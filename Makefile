# Atajos OPCIONALES. Cada objetivo muestra el comando real que ejecuta.
# Sin Make (p. ej. Windows), copia el comando de la derecha en la terminal.

.PHONY: help install lint train mlflow batch api drift test clean

help:                       ## Lista de objetivos
	@grep -E '^[a-z-]+:.*##' Makefile | sed 's/:.*##/ ->/'

install:                    ## uv sync
	uv sync

lint:                       ## uv run ruff check . && uv run ruff format --check .
	uv run ruff check .
	uv run ruff format --check .

train:                      ## uv run python -m mlops_course.train
	uv run python -m mlops_course.train

mlflow:                     ## uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

batch:                      ## uv run python -m mlops_course.predict
	uv run python -m mlops_course.predict

api:                        ## uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000
	uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000

drift:                      ## simular estable + informe, simular cambio + informe
	uv run python -m mlops_course.monitoring simular --escenario estable
	uv run python -m mlops_course.monitoring informe
	uv run python -m mlops_course.monitoring simular --escenario cambio
	uv run python -m mlops_course.monitoring informe

test:                       ## uv run pytest
	uv run pytest

clean:                      ## borra artefactos, informes, logs y la base de MLflow locales
	rm -rf artifacts reports logs mlruns mlartifacts mlflow.db data/monitoring
