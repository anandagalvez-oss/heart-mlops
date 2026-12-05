"""Entrenamiento, comparación y registro de modelos para Heart Disease.

Uso (desde la raíz del proyecto):

    uv run python -m mlops_course.train

Flujo:
1. Verifica el hash del CSV y crea la partición train/test (80/20).
2. Compara los experimentos de la configuración con validación cruzada
   SOLO sobre train. Cada experimento es un run de MLflow y una fila del
   registro `resultados/experimentos.csv`.
3. Elige el mejor según la métrica principal y lo reentrena con todo train.
4. Evalúa una única vez en test (junto a la baseline), guarda gráficos,
   pipeline (joblib), metadatos y registra el modelo en MLflow.
"""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from mlops_course.config import (
    PROJECT_ROOT,
    load_config,
    resolve_path,
    tracking_uri,
)
from mlops_course.data import FEATURES, load_data, split_data, x_y
from mlops_course.models import build_pipeline

METRICAS_CV = ["recall", "precision", "f1", "roc_auc", "accuracy"]


# ---------------------------------------------------------------------------
# Trazabilidad: datos y código
# ---------------------------------------------------------------------------
def sha256_archivo(ruta: Path) -> str:
    """Calcula el hash SHA-256 de un archivo (su "huella dactilar")."""
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def verificar_datos(cfg: dict) -> str:
    """Comprueba que el CSV coincide con el hash oficial y lo devuelve.

    Raises:
        ValueError: Si el CSV ha sido modificado.
    """
    hash_csv = sha256_archivo(resolve_path(cfg["datos"]["ruta"]))
    oficial = json.loads(
        resolve_path(cfg["datos"]["metadatos"]).read_text(encoding="utf-8")
    )
    if hash_csv != oficial["csv_sha256"]:
        raise ValueError("El CSV no coincide con el hash oficial: datos modificados")
    return hash_csv


def git_commit() -> dict[str, Any]:
    """Devuelve el commit actual y si hay cambios sin confirmar."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        cambios = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True
        ).strip()
        return {"commit": commit, "cambios_sin_commit": bool(cambios)}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "desconocido", "cambios_sin_commit": None}


# ---------------------------------------------------------------------------
# Evaluación y gráficos
# ---------------------------------------------------------------------------
def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, umbral: float) -> dict:
    """Métricas de clasificación sobre la clase positiva con el umbral dado."""
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= umbral).astype(int)
    return {
        "recall": recall_score(y, y_pred, zero_division=0),
        "precision": precision_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
        "accuracy": accuracy_score(y, y_pred),
    }


def figura_matriz_confusion(y_true, y_pred, titulo: str) -> Figure:
    """Matriz de confusión con recuentos (filas = real, columnas = predicho)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig = Figure(figsize=(4.5, 4))
    ax = fig.subplots()
    ConfusionMatrixDisplay(cm, display_labels=["Sin enf. (0)", "Con enf. (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(titulo)
    fig.tight_layout()
    return fig


def figura_roc(modelos: dict[str, Pipeline], X, y) -> Figure:
    """Curvas ROC de varios modelos sobre el mismo conjunto."""
    fig = Figure(figsize=(5, 4.5))
    ax = fig.subplots()
    for nombre, modelo in modelos.items():
        RocCurveDisplay.from_estimator(modelo, X, y, name=nombre, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Azar")
    ax.set_title("Curva ROC en test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------
def validacion_cruzada(cfg: dict, exp: dict, train: pd.DataFrame) -> dict:
    """Media de las métricas en validación cruzada estratificada sobre train."""
    cv = StratifiedKFold(
        n_splits=cfg["validacion"]["cv"], shuffle=True, random_state=cfg["semilla"]
    )
    resultados = cross_validate(
        build_pipeline(exp["tipo"], exp["parametros"]),
        *x_y(train),
        cv=cv,
        scoring=METRICAS_CV,
    )
    return {f"cv_{m}": float(np.mean(resultados[f"test_{m}"])) for m in METRICAS_CV}


def registrar_experimento(cfg: dict, exp: dict, metricas: dict, hash_csv: str) -> str:
    """Crea un run de MLflow con parámetros y métricas de CV. Devuelve run_id."""
    with mlflow.start_run(run_name=f"cv-{exp['nombre']}") as run:
        mlflow.log_params({"tipo": exp["tipo"], **exp["parametros"]})
        mlflow.log_metrics(metricas)
        mlflow.set_tags(
            {"fase": "comparacion_cv", "experimento": exp["nombre"], "datos": hash_csv}
        )
    return run.info.run_id


def elegir_mejor(cfg: dict, filas: list[dict]) -> dict:
    """Elige el experimento con mejor métrica principal en CV.

    Solo se consideran modelos supervisados (no la línea base) que alcanzan la
    precisión mínima configurada, para no premiar a un modelo que clasifica
    a casi todos los pacientes como enfermos.
    """
    sel = cfg["seleccion"]
    candidatos = [
        f
        for f in filas
        if f["tipo"] != "dummy" and f["cv_precision"] >= sel["precision_minima"]
    ]
    if not candidatos:
        raise RuntimeError("Ningún modelo alcanza la precisión mínima configurada")
    return max(candidatos, key=lambda f: f[f"cv_{sel['metrica']}"])


def save_artifacts(model: Pipeline, metadatos: dict[str, Any], cfg: dict) -> None:
    """Guarda el pipeline (joblib) y sus metadatos (JSON) en `artifacts/`."""
    ruta_modelo = resolve_path(cfg["artefactos"]["modelo"])
    ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ruta_modelo)
    ruta_metadatos = resolve_path(cfg["artefactos"]["metadatos"])
    with ruta_metadatos.open("w", encoding="utf-8") as f:
        json.dump(metadatos, f, indent=2, ensure_ascii=False)
    print(f"Modelo guardado en {ruta_modelo} y metadatos en {ruta_metadatos}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena y compara modelos")
    parser.add_argument("--entorno", default=None, help="dev (o APP_ENV)")
    args = parser.parse_args()

    cfg = load_config(args.entorno)
    umbral = cfg["umbral"]
    dir_resultados = resolve_path(cfg["resultados"]["dir"])
    dir_resultados.mkdir(parents=True, exist_ok=True)

    # 1. Datos verificados y partición -------------------------------------
    hash_csv = verificar_datos(cfg)
    df = load_data(resolve_path(cfg["datos"]["ruta"]))
    train, test = split_data(df, cfg["datos"]["test_size"], cfg["semilla"])
    X_train, y_train = x_y(train)
    X_test, y_test = x_y(test)
    print(f"Datos OK (sha256 {hash_csv[:12]}…) train={len(train)} test={len(test)}")

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg["mlflow"]["experimento"])

    # 2. Comparación con validación cruzada (solo train) -------------------
    filas = []
    for exp in cfg["experimentos"]:
        metricas = validacion_cruzada(cfg, exp, train)
        run_id = registrar_experimento(cfg, exp, metricas, hash_csv)
        filas.append(
            {
                "fecha": datetime.now().isoformat(timespec="seconds"),
                "experimento": exp["nombre"],
                "tipo": exp["tipo"],
                "parametros": json.dumps(exp["parametros"]),
                **{k: round(v, 4) for k, v in metricas.items()},
                "mlflow_run_id": run_id,
                "datos_sha256": hash_csv,
            }
        )
        print(
            f"  {exp['nombre']:<22} cv_recall={metricas['cv_recall']:.3f} "
            f"cv_precision={metricas['cv_precision']:.3f}"
        )

    registro = pd.DataFrame(filas)
    registro.to_csv(resolve_path(cfg["resultados"]["experimentos"]), index=False)

    # 3. Modelo elegido, reentrenado con todo train ------------------------
    mejor = elegir_mejor(cfg, filas)
    exp_mejor = next(
        e for e in cfg["experimentos"] if e["nombre"] == mejor["experimento"]
    )
    exp_base = next(e for e in cfg["experimentos"] if e["tipo"] == "dummy")
    print(f"Modelo elegido: {exp_mejor['nombre']}")

    modelo = build_pipeline(exp_mejor["tipo"], exp_mejor["parametros"])
    modelo.fit(X_train, y_train)
    base = build_pipeline(exp_base["tipo"], exp_base["parametros"])
    base.fit(X_train, y_train)

    # 4. Evaluación final en test (una sola vez) ---------------------------
    m_test = evaluate(modelo, X_test, y_test, umbral)
    m_base = evaluate(base, X_test, y_test, umbral)
    y_pred = (modelo.predict_proba(X_test)[:, 1] >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    figuras = {
        "matriz_confusion_test.png": figura_matriz_confusion(
            y_test, y_pred, f"{exp_mejor['nombre']} (test)"
        ),
        "matriz_confusion_baseline.png": figura_matriz_confusion(
            y_test, base.predict(X_test), "Línea base (test)"
        ),
        "curva_roc_test.png": figura_roc(
            {exp_mejor["nombre"]: modelo, "baseline": base}, X_test, y_test
        ),
    }
    for nombre, fig in figuras.items():
        fig.savefig(dir_resultados / nombre, dpi=120)

    with mlflow.start_run(run_name=f"final-{exp_mejor['nombre']}") as run:
        mlflow.log_params({"tipo": exp_mejor["tipo"], **exp_mejor["parametros"]})
        mlflow.log_param("umbral", umbral)
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        mlflow.log_metrics({f"baseline_test_{k}": v for k, v in m_base.items()})
        mlflow.log_dict(cfg, "config.yaml")
        for nombre, fig in figuras.items():
            mlflow.log_figure(fig, f"graficos/{nombre}")
        info = mlflow.sklearn.log_model(
            modelo,
            name="model",
            input_example=X_train.head(3),
            registered_model_name=cfg["mlflow"]["modelo_registrado"],
            serialization_format="cloudpickle",
        )
        codigo = git_commit()
        mlflow.set_tags({"fase": "final", "datos": hash_csv, **codigo})

    version = f"{cfg['mlflow']['modelo_registrado']}-v{info.registered_model_version}"
    resumen_test = {
        "modelo": exp_mejor["nombre"],
        "model_version": version,
        "umbral": umbral,
        "test": {k: round(v, 4) for k, v in m_test.items()},
        "baseline_test": {k: round(v, 4) for k, v in m_base.items()},
        "matriz_confusion": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    resolve_path(cfg["resultados"]["metricas_test"]).write_text(
        json.dumps(resumen_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metadatos = {
        "model_version": version,
        "mlflow_run_id": run.info.run_id,
        "experimento": exp_mejor["nombre"],
        "tipo": exp_mejor["tipo"],
        "parametros": exp_mejor["parametros"],
        "umbral": umbral,
        "features": FEATURES,
        "datos": {"ruta": cfg["datos"]["ruta"], "sha256": hash_csv},
        "codigo": codigo,
        "entorno": cfg["entorno"],
        "sklearn": sklearn.__version__,
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "metricas_test": resumen_test["test"],
    }
    save_artifacts(modelo, metadatos, cfg)

    # 5. Comprobación: el artefacto guardado predice igual que en memoria ---
    recargado = joblib.load(resolve_path(cfg["artefactos"]["modelo"]))
    assert np.allclose(recargado.predict_proba(X_test), modelo.predict_proba(X_test))

    print(f"\nVersión: {version} | run {run.info.run_id}")
    print("Test (modelo vs línea base):")
    for k in m_test:
        print(f"  {k:<10} {m_test[k]:.3f} | {m_base[k]:.3f}")
    print(f"Matriz de confusión: TN={tn} FP={fp} FN={fn} TP={tp}")


if __name__ == "__main__":
    main()