"""Construcción del pipeline de entrenamiento (preprocesamiento + modelo).

`build_estimator` es una *factory simple*: una función que construye el
clasificador indicado en la configuración y falla de forma explícita si el tipo
no está soportado. No hace falta una jerarquía de clases para esto.
"""


from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops_course.data import CATEGORIAS, CATEGORICAS, NUMERICAS

ESTIMADORES = {
    "dummy": DummyClassifier,
    "regresion_logistica": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def build_estimator(tipo: str, parametros: dict[str, Any] | None = None):
    """Factory simple: devuelve el clasificador sin entrenar.

    Args:
        tipo: Clave del clasificador en ESTIMADORES.
        parametros: Hiperparámetros del clasificador.

    Returns:
        Clasificador de scikit-learn sin entrenar.

    Raises:
        ValueError: Si el tipo no está soportado.
    """
    if tipo not in ESTIMADORES:
        raise ValueError(
            f"Tipo de modelo no soportado: {tipo!r}. Usa {list(ESTIMADORES)}"
        )
    return ESTIMADORES[tipo](**(parametros or {}))


def build_pipeline(tipo: str, parametros: dict[str, Any] | None = None) -> Pipeline:
    """Preprocesamiento + clasificador en un único objeto.

    Al estar dentro del pipeline, la imputación, el escalado y el one-hot se
    ajustan solo con los datos de `fit` (train), lo que evita fuga de
    información hacia validación o test.

    Args:
        tipo: Clave del clasificador en ESTIMADORES.
        parametros: Hiperparámetros del clasificador.

    Returns:
        Pipeline con los pasos "preprocesamiento" y "clasificador".
    """
    numericas = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]
    )
    categoricas = Pipeline(
        [
            # Los ausentes de `ca` y `thal` se sustituyen por el valor más
            # frecuente en train.
            ("imputar", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[CATEGORIAS[c] for c in CATEGORICAS],
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    preprocesamiento = ColumnTransformer(
        [
            ("numericas", numericas, NUMERICAS),
            ("categoricas", categoricas, CATEGORICAS),
        ]
    )
    return Pipeline(
        [
            ("preprocesamiento", preprocesamiento),
            ("clasificador", build_estimator(tipo, parametros)),
        ]
    )