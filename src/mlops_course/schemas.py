"""Contrato de entrada/salida del servicio de predicción.

Lo comparten la API y la inferencia batch, de modo que ambas vías validan
los datos con las mismas reglas. Los rangos admitidos siguen el diccionario
de `data/alt/README.md`, con un margen razonable en las variables numéricas.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EJEMPLO_VALIDO = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
}


class Paciente(BaseModel):
    """Una fila de entrada con las 13 variables predictoras (sin `target`)."""

    # extra="forbid": un campo desconocido (p. ej. `target` o una errata)
    # se rechaza en lugar de ignorarse en silencio.
    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"examples": [EJEMPLO_VALIDO]}
    )

    age: int = Field(ge=1, le=120, description="Edad en años")
    sex: Literal[0, 1] = Field(description="0 femenino, 1 masculino")
    cp: Literal[1, 2, 3, 4] = Field(description="Tipo de dolor torácico")
    trestbps: int = Field(ge=50, le=250, description="Presión en reposo (mmHg)")
    chol: int = Field(ge=50, le=700, description="Colesterol sérico (mg/dl)")
    fbs: Literal[0, 1] = Field(description="Glucemia en ayunas > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Electrocardiograma en reposo")
    thalach: int = Field(ge=50, le=250, description="Frecuencia cardíaca máxima")
    exang: Literal[0, 1] = Field(description="Angina inducida por ejercicio")
    oldpeak: float = Field(ge=0, le=10, allow_inf_nan=False, description="Depresión ST")
    slope: Literal[1, 2, 3] = Field(description="Pendiente del segmento ST")
    # `ca` y `thal` admiten ausentes, igual que en los datos de entrenamiento;
    # el pipeline los imputa.
    ca: Literal[0, 1, 2, 3] | None = Field(default=None, description="Vasos (0-3)")
    thal: Literal[3, 6, 7] | None = Field(default=None, description="Talasemia")


class Prediccion(BaseModel):
    """Respuesta de POST /predict."""

    clase: Literal[0, 1] = Field(description="1 = presencia de enfermedad")
    probabilidad: float = Field(ge=0, le=1, allow_inf_nan=False)
    umbral: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: str = Field(min_length=1)
