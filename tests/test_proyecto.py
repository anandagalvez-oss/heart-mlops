"""Comprobaciones automatizadas del proyecto Heart Disease.

Ejecutar desde la raíz del proyecto, después de entrenar:

    uv run python -m mlops_course.train
    uv run pytest

Cubren lo que pide el enunciado: carga del pipeline, predicción válida y
rechazo de entradas inválidas (en la API y en batch), además de la
integridad de los datos y la partición.
"""

import hashlib
import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mlops_course.api import app
from mlops_course.config import load_config, resolve_path
from mlops_course.data import FEATURES, TARGET, load_data, split_data, x_y
from mlops_course.models import build_pipeline
from mlops_course.predict import batch_predict, load_model, predict_df
from mlops_course.schemas import EJEMPLO_VALIDO, Paciente

CFG = load_config()
HAY_MODELO = resolve_path(CFG["artefactos"]["modelo"]).exists()
requiere_modelo = pytest.mark.skipif(
    not HAY_MODELO,
    reason="Falta artifacts/model.joblib: ejecuta antes "
    "`uv run python -m mlops_course.train`",
)


@pytest.fixture(scope="module")
def particion():
    df = load_data(resolve_path(CFG["datos"]["ruta"]))
    return split_data(df, CFG["datos"]["test_size"], CFG["semilla"])


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


# --- Datos -----------------------------------------------------------------
def test_hash_del_csv_coincide_con_el_oficial():
    ruta = resolve_path(CFG["datos"]["ruta"])
    oficial = json.loads(resolve_path(CFG["datos"]["metadatos"]).read_text("utf-8"))
    assert hashlib.sha256(ruta.read_bytes()).hexdigest() == oficial["csv_sha256"]


def test_particion_estratificada_y_sin_solape(particion):
    train, test = particion
    assert (len(train), len(test)) == (242, 61)
    assert set(train.index).isdisjoint(test.index)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01


# --- Pipeline --------------------------------------------------------------
def test_pipeline_se_guarda_y_recarga_igual(particion, tmp_path):
    """El pipeline (preprocesamiento + modelo) sobrevive a joblib sin cambios."""
    train, test = particion
    modelo = build_pipeline("regresion_logistica", {"max_iter": 1000})
    modelo.fit(*x_y(train))
    ruta = tmp_path / "modelo.joblib"
    joblib.dump(modelo, ruta)
    recargado = joblib.load(ruta)
    X_test = test[FEATURES]
    assert (recargado.predict_proba(X_test) == modelo.predict_proba(X_test)).all()


@requiere_modelo
def test_artefacto_carga_con_metadatos_trazables():
    modelo, metadatos = load_model(CFG)
    assert hasattr(modelo, "predict_proba")
    for clave in ("model_version", "mlflow_run_id", "datos", "codigo", "umbral"):
        assert clave in metadatos
    sha = hashlib.sha256(resolve_path(CFG["datos"]["ruta"]).read_bytes()).hexdigest()
    assert metadatos["datos"]["sha256"] == sha


@requiere_modelo
def test_pipeline_imputa_ausentes_en_ca_y_thal():
    modelo, metadatos = load_model(CFG)
    fila = pd.DataFrame([{**EJEMPLO_VALIDO, "ca": None, "thal": None}])
    pred = predict_df(modelo, fila, metadatos["umbral"])
    assert 0 <= pred["probabilidad"].iloc[0] <= 1


# --- Contrato --------------------------------------------------------------
@pytest.mark.parametrize(
    "cambio",
    [{"cp": 9}, {"age": -3}, {"chol": "alto"}, {"target": 1}],
    ids=["codigo_no_admitido", "fuera_de_rango", "tipo_incorrecto", "campo_extra"],
)
def test_contrato_rechaza_entradas_invalidas(cambio):
    with pytest.raises(ValidationError):
        Paciente(**{**EJEMPLO_VALIDO, **cambio})


# --- API -------------------------------------------------------------------
@requiere_modelo
def test_api_health(cliente):
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["status"] == "ok"


@requiere_modelo
def test_api_prediccion_valida(cliente):
    respuesta = cliente.post("/predict", json=EJEMPLO_VALIDO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["clase"] in (0, 1)
    assert 0 <= cuerpo["probabilidad"] <= 1
    assert cuerpo["model_version"].startswith(CFG["mlflow"]["modelo_registrado"])


@requiere_modelo
def test_api_rechaza_entrada_invalida_con_mensaje_claro(cliente):
    invalido = {**EJEMPLO_VALIDO, "cp": 9, "target": 1}
    respuesta = cliente.post("/predict", json=invalido)
    assert respuesta.status_code == 422
    campos = {e["campo"] for e in respuesta.json()["errores"]}
    assert campos == {"cp", "target"}


# --- Batch -----------------------------------------------------------------
@requiere_modelo
def test_batch_conserva_filas_y_marca_errores(tmp_path):
    salida = tmp_path / "pred.csv"
    resultado = batch_predict(
        CFG, resolve_path("ejemplos/lote_con_errores.csv"), salida
    )
    assert len(resultado) == 4
    assert resultado["error"].notna().sum() == 3
    assert resultado.loc[0, "clase"] in (0, 1)


@requiere_modelo
def test_batch_rechaza_columnas_incorrectas(tmp_path):
    entrada = tmp_path / "malo.csv"
    pd.DataFrame([{**EJEMPLO_VALIDO, "target": 1}]).to_csv(entrada, index=False)
    with pytest.raises(ValueError, match="target"):
        batch_predict(CFG, entrada, tmp_path / "salida.csv")
