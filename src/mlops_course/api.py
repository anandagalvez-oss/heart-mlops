"""API de predicción con FastAPI.

Arranque (desde la raíz del proyecto):

    uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000

Documentación interactiva: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from mlops_course.config import load_config
from mlops_course.predict import load_model, predict_df, registrar_inferencia
from mlops_course.schemas import Paciente, Prediccion

# Estado compartido por los endpoints; se rellena una vez al arrancar.
estado: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga configuración y modelo al arrancar (no en cada petición).

    Si el artefacto no existe, la API arranca igualmente: /health informa del
    problema y /predict responde 503 con un mensaje comprensible.
    """
    estado["cfg"] = load_config()
    try:
        modelo, metadatos = load_model(estado["cfg"])
        estado.update(
            modelo=modelo,
            umbral=metadatos["umbral"],
            model_version=metadatos["model_version"],
        )
        print(f"Modelo {estado['model_version']} cargado (umbral {estado['umbral']})")
    except FileNotFoundError as error:
        estado["error_carga"] = str(error)
        print(f"AVISO: {error}")
    yield
    estado.clear()


app = FastAPI(
    title="API Heart Disease (uso académico, no clínico)",
    version="1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def errores_de_validacion(request: Request, exc: RequestValidationError):
    """Devuelve los errores de entrada en un formato breve y comprensible."""
    errores = [
        {
            "campo": ".".join(str(p) for p in e["loc"] if p != "body") or "body",
            "mensaje": e["msg"],
        }
        for e in exc.errors()
    ]
    campos = [e["campo"] for e in errores]
    if "cfg" in estado:
        registrar_inferencia(
            estado["cfg"],
            "api",
            estado.get("model_version", "sin_modelo"),
            1,
            1,
            campos,
        )
    return JSONResponse(
        status_code=422,
        content={"detail": "Entrada no válida", "errores": errores},
    )


@app.get("/health")
def health() -> dict:
    """Estado de la API y versión del modelo cargado."""
    if "modelo" in estado:
        return {"status": "ok", "model_version": estado["model_version"]}
    return {"status": "sin_modelo", "detalle": estado.get("error_carga")}


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    """Predice la probabilidad de presencia de enfermedad de un paciente.

    FastAPI valida la entrada con `Paciente` antes de llegar aquí; si no la
    cumple, responde 422 con la lista de campos incorrectos.
    """
    if "modelo" not in estado:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no disponible. {estado.get('error_carga', '')}",
        )
    df = pd.DataFrame([paciente.model_dump()])
    pred = predict_df(estado["modelo"], df, estado["umbral"])
    registrar_inferencia(estado["cfg"], "api", estado["model_version"], 1, 0)
    return Prediccion(
        clase=int(pred["clase"].iloc[0]),
        probabilidad=round(float(pred["probabilidad"].iloc[0]), 4),
        umbral=float(estado["umbral"]),
        model_version=estado["model_version"],
    )