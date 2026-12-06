"""Carga del modelo y predicción (en memoria y batch sobre CSV).

Uso batch, desde la raíz del proyecto:

    uv run python -m mlops_course.predict --input ejemplos/lote_valido.csv \
        --output reports/predicciones.csv

Cada fila se valida con el mismo contrato que la API (`schemas.Paciente`).
Las filas válidas reciben predicción; las inválidas se conservan con un
mensaje en la columna `error`, de modo que la salida mantiene la
correspondencia con las filas de entrada.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import ValidationError

from mlops_course.config import load_config, resolve_path
from mlops_course.data import FEATURES, TARGET
from mlops_course.schemas import Paciente


def load_model(cfg: dict) -> tuple[Any, dict]:
    """Carga el pipeline local y sus metadatos desde las rutas de la configuración.

    Solo se cargan artefactos joblib generados por nosotros: deserializar un
    fichero no confiable puede ejecutar código.

    Raises:
        FileNotFoundError: Si falta el modelo o sus metadatos.
    """
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])
    for ruta in (ruta_modelo, ruta_metadatos):
        if not ruta.exists():
            raise FileNotFoundError(
                f"No existe {ruta.name}. Entrena primero el modelo con: "
                "uv run python -m mlops_course.train"
            )
    modelo = joblib.load(ruta_modelo)
    metadatos = json.loads(ruta_metadatos.read_text(encoding="utf-8"))
    return modelo, metadatos


def predict_df(model, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Devuelve `probabilidad` de la clase positiva y `clase` para cada fila."""
    y_proba = model.predict_proba(df[FEATURES])[:, 1]
    return pd.DataFrame(
        {"probabilidad": y_proba, "clase": (y_proba >= umbral).astype(int)},
        index=df.index,
    )


def describir_error(error: ValidationError) -> str:
    """Resume un error de validación sin incluir los valores clínicos."""
    partes = []
    for e in error.errors():
        campo = ".".join(str(p) for p in e["loc"]) or "fila"
        partes.append(f"{campo}: {e['msg']}")
    return "; ".join(partes)


def validar_columnas(df: pd.DataFrame) -> None:
    """Comprueba que el CSV tiene exactamente las columnas esperadas.

    Raises:
        ValueError: Si incluye `target`, columnas desconocidas o le faltan.
    """
    if TARGET in df.columns:
        raise ValueError("El CSV de inferencia no debe incluir la columna 'target'")
    faltan = [c for c in FEATURES if c not in df.columns]
    sobran = [c for c in df.columns if c not in FEATURES]
    if faltan or sobran:
        raise ValueError(f"Columnas incorrectas. Faltan: {faltan}. Sobran: {sobran}")


def registrar_inferencia(
    cfg: dict, origen: str, version: str, n: int, n_errores: int, errores=None
) -> None:
    """Añade una línea al registro de inferencia (sin valores clínicos)."""
    ruta = resolve_path(cfg["inferencia"]["registro"])
    ruta.parent.mkdir(parents=True, exist_ok=True)
    entrada = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "origen": origen,
        "model_version": version,
        "registros": n,
        "errores": n_errores,
        # Solo los nombres de los campos con error, nunca sus valores.
        "campos_con_error": sorted(set(errores or [])),
    }
    with ruta.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entrada, ensure_ascii=False) + "\n")


def batch_predict(cfg: dict, entrada: Path, salida: Path) -> pd.DataFrame:
    """Predicción batch: valida, predice y guarda el resultado con la versión."""
    modelo, metadatos = load_model(cfg)
    umbral, version = metadatos["umbral"], metadatos["model_version"]

    df = pd.read_csv(entrada)
    validar_columnas(df)

    # Validación fila a fila con el mismo contrato que la API.
    validas, errores, campos = [], {}, []
    for i, fila in df.iterrows():
        datos = {k: (None if pd.isna(v) else v) for k, v in fila.items()}
        try:
            validas.append((i, Paciente(**datos).model_dump()))
        except ValidationError as e:
            errores[i] = describir_error(e)
            campos += [str(err["loc"][0]) for err in e.errors() if err["loc"]]

    resultado = df.copy()
    resultado.insert(0, "fila", range(1, len(df) + 1))
    resultado["probabilidad"] = None
    resultado["clase"] = None
    if validas:
        indices, filas = zip(*validas, strict=True)
        X = pd.DataFrame(list(filas), index=list(indices))
        pred = predict_df(modelo, X, umbral)
        resultado.loc[pred.index, "probabilidad"] = pred["probabilidad"].round(4)
        resultado.loc[pred.index, "clase"] = pred["clase"]
    resultado["error"] = pd.Series(errores, dtype="object")
    resultado["umbral"] = umbral
    resultado["model_version"] = version

    salida.parent.mkdir(parents=True, exist_ok=True)
    resultado.to_csv(salida, index=False)
    registrar_inferencia(cfg, "batch", version, len(df), len(errores), campos)
    print(
        f"{len(df)} filas procesadas con {version}: "
        f"{len(validas)} predicciones y {len(errores)} con error -> {salida}"
    )
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicción batch sobre un CSV")
    parser.add_argument("--entorno", default=None)
    parser.add_argument("--input", default="ejemplos/lote_valido.csv")
    parser.add_argument("--output", default="reports/predicciones.csv")
    args = parser.parse_args()
    cfg = load_config(args.entorno)
    try:
        resultado = batch_predict(
            cfg, resolve_path(args.input), resolve_path(args.output)
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from None
    columnas = ["fila", "probabilidad", "clase", "error", "model_version"]
    print(resultado[columnas].to_string(index=False))


if __name__ == "__main__":
    main()