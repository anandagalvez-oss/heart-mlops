"""Carga, validación y partición del dataset Heart Disease (Cleveland)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

NUMERICAS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERICAS + CATEGORICAS
TARGET = "target"

# Códigos admitidos según el diccionario de data/alt/README.md
CATEGORIAS = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}

def load_data(ruta: str | Path, es_entrenamiento: bool = True) -> pd.DataFrame:
    """Lee el CSV y comprueba columnas. Si es inferencia, rechaza `target`.
    Args:
        ruta: Ruta al archivo CSV.
        es_entrenamiento: Indica si los datos que se cargan son de entrenamiento 
        (contendrán el target). Por defecto es True.
    
    Returns:
        DataFrame con los datos cargados.
    """
    df = pd.read_csv(ruta)
    esperadas = [*FEATURES, TARGET] if es_entrenamiento else FEATURES
    faltan = [c for c in esperadas if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en {Path(ruta).name}: {faltan}")
    if not es_entrenamiento and TARGET in df.columns:

        raise ValueError("El CSV de inferencia no debe incluir la columna 'target'")
    return df

def split_data(
    df: pd.DataFrame, test_size: float, semilla: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partición reproducible y estratificada en train / validación / test.

     Comprueba antes que no haya duplicados, para que un mismo registro
    no quede repartido entre entrenamiento y test.
    Args:
        df: DataFrame con los datos completos.
        test_size: Fracción de datos a reservar para el conjunto de test.
        semilla: Semilla para la aleatoriedad.

    Returns:
        Tupla con (train, test) DataFrames.
    """
    n_dup = df.duplicated(subset=FEATURES).sum()
    if n_dup:
        raise ValueError(f"Hay {n_dup} filas duplicadas: elimínalas antes del split")
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[TARGET], random_state=semilla
    )
    return train, test


def x_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features y target."""
    X = df[FEATURES]
    y = df[TARGET]
    return X, y
