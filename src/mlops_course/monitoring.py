"""Monitorización: simulación de drift e informe con Evidently.

Uso (desde la raíz del proyecto, con el modelo ya entrenado):

    uv run python -m mlops_course.monitoring simular --escenario estable
    uv run python -m mlops_course.monitoring informe
    uv run python -m mlops_course.monitoring simular --escenario cambio
    uv run python -m mlops_course.monitoring informe

Cada `informe` guarda `resultados/drift_<escenario>.html` y `.json`. Si ya
existe el del control (`estable`), el de `cambio` indica qué alertas son
nuevas respecto a él: con muestras pequeñas el control también puede dar
alertas por azar, y esas no deben atribuirse al cambio simulado. Se
consideran atribuibles al cambio las alertas nuevas o cuyo p-valor es al
menos 10 veces menor que en el control.

Escenarios de `simular`:

- `estable`: el lote actual es una copia del test sin cambios. Sirve de
  control: con datos sin cambios no deberían aparecer alertas, o muy pocas.
- `cambio`: el lote actual es una copia del test con un cambio controlado
  en dos variables (configurable en `monitorizacion.cambios` del YAML).

La referencia es siempre la partición de entrenamiento. Ni el CSV original
ni el test usado en la evaluación se modifican: se trabaja sobre copias.

Método (Evidently, `DataDriftPreset`): para muestras pequeñas aplica la
prueba de Kolmogorov-Smirnov a las variables numéricas y chi-cuadrado a las
categóricas. Una columna se marca con drift si su p-valor es < 0,05. Además
se compara la probabilidad predicha por el modelo (prediction drift).

Importante: el drift solo indica que los DATOS DE ENTRADA han cambiado.
Sin etiquetas del lote actual no se puede medir si el modelo ha perdido
rendimiento, y una alerta no justifica reentrenar automáticamente.
"""

import argparse
import json
from datetime import datetime

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops_course.config import load_config, resolve_path
from mlops_course.data import CATEGORICAS, FEATURES, NUMERICAS, load_data, split_data
from mlops_course.predict import load_model, predict_df


def particiones(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (train, test) con la misma partición que el entrenamiento."""
    df = load_data(resolve_path(cfg["datos"]["ruta"]))
    return split_data(df, cfg["datos"]["test_size"], cfg["semilla"])


def simular_lote(test: pd.DataFrame, escenario: str, cambios: dict) -> pd.DataFrame:
    """Construye el lote «actual» a partir de una COPIA del test.

    Args:
        test: Partición de test (no se modifica).
        escenario: `estable` (sin cambios) o `cambio` (cambio controlado).
        cambios: Diccionario {columna: incremento} que se suma en `cambio`.

    Returns:
        Copia del test, sin `target` (en producción no habría etiquetas).
    """
    actual = test[FEATURES].copy()
    if escenario == "cambio":
        for columna, incremento in cambios.items():
            actual[columna] = actual[columna] + incremento
    elif escenario != "estable":
        raise ValueError(f"Escenario desconocido: {escenario}")
    return actual.reset_index(drop=True)


def con_probabilidad(model, df: pd.DataFrame, umbral: float) -> pd.DataFrame:
    """Añade la probabilidad predicha para vigilar también la salida."""
    return df.assign(probabilidad=predict_df(model, df, umbral)["probabilidad"])


def informe_drift(referencia: pd.DataFrame, actual: pd.DataFrame, salida) -> dict:
    """Compara referencia y actual con Evidently y guarda el informe HTML.

    Returns:
        Diccionario por columna con método, p-valor, umbral y si hay drift.
    """
    definicion = DataDefinition(
        numerical_columns=[*NUMERICAS, "probabilidad"],
        categorical_columns=CATEGORICAS,
    )
    columnas = [*FEATURES, "probabilidad"]
    ref = Dataset.from_pandas(referencia[columnas], data_definition=definicion)
    act = Dataset.from_pandas(actual[columnas], data_definition=definicion)
    snapshot = Report([DataDriftPreset()]).run(current_data=act, reference_data=ref)
    salida.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(salida))

    resumen = {}
    for metrica in snapshot.dict()["metrics"]:
        if metrica["metric_name"].startswith("ValueDrift("):
            config = metrica["config"]
            metodo, umbral, valor = (
                config["method"],
                config["threshold"],
                metrica["value"],
            )
            # p-valor pequeño (o distancia grande) indica drift.
            drift = valor < umbral if "p_value" in metodo else valor > umbral
            resumen[config["column"]] = {
                "metodo": metodo,
                "valor": round(float(valor), 4),
                "umbral": umbral,
                "drift": bool(drift),
            }
    return resumen


def estadisticas(referencia: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Medias de referencia y actual de las numéricas y la probabilidad."""
    columnas = [*NUMERICAS, "probabilidad"]
    tabla = pd.DataFrame(
        {
            "media_referencia": referencia[columnas].mean(),
            "media_actual": actual[columnas].mean(),
        }
    )
    tabla["diferencia"] = tabla["media_actual"] - tabla["media_referencia"]
    return tabla.round(3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simula drift y genera el informe")
    parser.add_argument("accion", choices=["simular", "informe"])
    parser.add_argument("--escenario", default="cambio", choices=["estable", "cambio"])
    parser.add_argument("--entorno", default=None)
    args = parser.parse_args()

    cfg = load_config(args.entorno)
    mon = cfg["monitorizacion"]
    ruta_ref, ruta_act = resolve_path(mon["referencia"]), resolve_path(mon["actual"])

    if args.accion == "simular":
        train, test = particiones(cfg)
        actual = simular_lote(test, args.escenario, mon["cambios"])
        ruta_ref.parent.mkdir(parents=True, exist_ok=True)
        train[FEATURES].to_csv(ruta_ref, index=False)
        actual.to_csv(ruta_act, index=False)
        # Se guarda qué escenario se simuló para que el informe lo indique.
        ruta_act.with_suffix(".json").write_text(
            json.dumps({"escenario": args.escenario, "cambios": mon["cambios"]}),
            encoding="utf-8",
        )
        print(f"Referencia (train): {len(train)} filas -> {ruta_ref}")
        print(f"Actual ({args.escenario}): {len(actual)} filas -> {ruta_act}")
        if args.escenario == "cambio":
            print(f"Cambios aplicados a la copia del test: {mon['cambios']}")
        return

    # Acción `informe` ------------------------------------------------------
    model, metadatos = load_model(cfg)
    umbral = metadatos["umbral"]
    referencia = con_probabilidad(model, pd.read_csv(ruta_ref), umbral)
    actual = con_probabilidad(model, pd.read_csv(ruta_act), umbral)
    simulacion = json.loads(ruta_act.with_suffix(".json").read_text(encoding="utf-8"))

    escenario = simulacion["escenario"]
    dir_salida = resolve_path(mon["salida"])
    ruta_html = dir_salida / f"drift_{escenario}.html"
    ruta_resumen = dir_salida / f"drift_{escenario}.json"
    resumen = informe_drift(referencia, actual, ruta_html)
    tabla = estadisticas(referencia, actual)
    con_drift = [c for c, r in resumen.items() if r["drift"]]

    # Comparación con el control: alertas nuevas o mucho más fuertes que
    # las que ya aparecían sin ningún cambio (factor 10 en el p-valor).
    ruta_control = dir_salida / "drift_estable.json"
    nuevas = None
    if escenario == "cambio" and ruta_control.exists():
        control = json.loads(ruta_control.read_text(encoding="utf-8"))["detalle"]
        nuevas = [
            c
            for c in con_drift
            if not control[c]["drift"] or resumen[c]["valor"] < control[c]["valor"] / 10
        ]

    resultado = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "model_version": metadatos["model_version"],
        "escenario": escenario,
        "cambios_simulados": simulacion["cambios"] if escenario == "cambio" else {},
        "filas_referencia": len(referencia),
        "filas_actual": len(actual),
        "criterio": "p-valor < 0.05 (K-S numéricas, chi-cuadrado categóricas)",
        "columnas_con_drift": con_drift,
        "atribuibles_al_cambio": nuevas,
        "positivos_predichos": {
            "referencia": round(float((referencia.probabilidad >= umbral).mean()), 3),
            "actual": round(float((actual.probabilidad >= umbral).mean()), 3),
        },
        "detalle": resumen,
        "medias": tabla.to_dict(orient="index"),
    }
    ruta_resumen.write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Escenario: {escenario} | modelo {metadatos['model_version']}")
    print(f"Referencia {len(referencia)} filas | actual {len(actual)} filas\n")
    for columna, r in resumen.items():
        marca = "DRIFT" if r["drift"] else "ok"
        print(f"  {columna:<13} {marca:<5} p-valor={r['valor']:.4f} ({r['metodo']})")
    print("\nMedias (referencia vs actual):")
    print(tabla.to_string())
    print(
        f"\n% pacientes clasificados como enfermos: "
        f"ref {resultado['positivos_predichos']['referencia']:.1%} | "
        f"actual {resultado['positivos_predichos']['actual']:.1%}"
    )
    print(f"Columnas con alerta: {con_drift}")
    if nuevas is not None:
        print(f"Alertas atribuibles al cambio (vs control): {nuevas}")
    print(f"\nInforme HTML: {ruta_html}")
    print(f"Resumen JSON: {ruta_resumen}")


if __name__ == "__main__":
    main()
