# Heart Disease MLOps

Proyecto final de la asignatura Introducción al MLOps (Máster en Data Analytics & Science, PontIA).

- **Autora:** Ananda Gálvez González (trabajo individual)
- **Repositorio:** <https://github.com/anandagalvez-oss/heart-mlops>

> ⚠️ **Proyecto exclusivamente académico:** no es una herramienta de diagnóstico ni debe usarse para tomar decisiones clínicas.

Solución reproducible que entrena y guarda un pipeline de clasificación, registra los experimentos, ofrece predicciones por lotes (batch) y por HTTP (API) y analiza el drift de los datos de entrada.

```text
datos verificados (hash) ─▶ train.py ─▶ pipeline.joblib + metadatos + MLflow
                                              │
                         ┌────────────────────┼────────────────────┐
                         ▼                    ▼                    ▼
                  predict.py (batch)    api.py (FastAPI)    monitoring.py (drift)
                         └──────── logs/inferencia.jsonl ──┘
```

---

## 1. Datos

| | |
|---|---|
| **Fuente** | [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), subconjunto Cleveland, copia docente `cleveland-binary-v1` |
| **Autores y cita** | Janosi, A., Steinbrunn, W., Pfisterer, M. y Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository. <https://doi.org/10.24432/C52P4X> |
| **Licencia** | CC BY 4.0 |
| **Archivo** | `data/alt/heart_disease.csv` |
| **SHA-256** | `6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58` |

### Integridad de los datos

El hash SHA-256 funciona como la huella dactilar del archivo: si cambia un solo carácter del CSV, el hash cambia por completo. El entrenamiento lo comprueba antes de empezar y se detiene si el CSV ha sido modificado.

Git en Windows convierte por defecto los finales de línea de los archivos de texto del formato LF (Linux/Mac) al formato CRLF (Windows). Si eso le ocurriera al CSV, su hash cambiaría y la comprobación de integridad fallaría en el ordenador de quien clone el repositorio. Por ello se añade el archivo `.gitattributes`, que impide ese cambio en `data/` y fija LF en el resto de archivos, para que el hash sea el mismo en cualquier ordenador.

### Diccionario de variables

| Columna | Tipo / códigos | Significado |
|---|---|---|
| `age` | Numérica | Edad en años |
| `sex` | Categórica: 0, 1 | 0 femenino, 1 masculino |
| `cp` | Categórica: 1–4 | Tipo de dolor torácico: 1 angina típica, 2 atípica, 3 dolor no anginoso, 4 asintomático |
| `trestbps` | Numérica | Presión arterial en reposo (mmHg) |
| `chol` | Numérica | Colesterol sérico (mg/dl) |
| `fbs` | Categórica: 0, 1 | Glucemia en ayunas > 120 mg/dl: 1 sí, 0 no |
| `restecg` | Categórica: 0–2 | Electrocardiograma en reposo: 0 normal, 1 anomalía ST-T, 2 hipertrofia ventricular izquierda |
| `thalach` | Numérica | Frecuencia cardíaca máxima alcanzada |
| `exang` | Categórica: 0, 1 | Angina inducida por ejercicio: 1 sí, 0 no |
| `oldpeak` | Numérica | Depresión del segmento ST inducida por ejercicio |
| `slope` | Categórica: 1–3 | Pendiente del segmento ST: 1 ascendente, 2 plana, 3 descendente |
| `ca` | Categórica: 0–3 (admite ausentes) | Número de vasos principales coloreados por fluoroscopia |
| `thal` | Categórica: 3, 6, 7 (admite ausentes) | Talasemia: 3 normal, 6 defecto fijo, 7 defecto reversible |
| `target` | Binaria: 0, 1 | Variable objetivo: 0 ausencia, 1 presencia de enfermedad |

`target` nunca se usa como variable predictora ni se admite en las entradas de inferencia.

### EDA breve (`notebooks/alt_heart_disease.ipynb`)

- **Tamaño:** 303 filas, 13 variables predictoras y `target`.
- **Clases:** 164 negativos y 139 positivos (45,9 % positivos), bastante equilibradas.
- **Ausentes (sin datos):** 4 en `ca` y 2 en `thal`. Se imputan dentro del pipeline (ver apartado 5).
- **Duplicados:** 0. El código lo comprueba antes de la partición para que ningún registro quede repartido entre entrenamiento y test.
- **Partición:** estratificada 80/20 con semilla 42, con 242 filas de entrenamiento y 61 de test, ambas con un 45,9 % de positivos. Estratificar garantiza que el test sea representativo: con solo 61 filas, un reparto al azar podría desequilibrar las clases.
- **Atípicos:** `chol` llega a 564 mg/dl, cuando el 75 % de las personas está por debajo de 275. Se conserva por ser clínicamente posible y para no modificar la copia oficial.
- **Tipos:** `ca` y `thal` aparecen como decimales porque pandas no puede guardar ausentes en columnas de enteros. Son códigos, no cantidades, y se tratan como categóricas.

---

## 2. Preparar el entorno

Requisitos: [uv](https://docs.astral.sh/uv/) y Git. uv instala Python 3.12 (`.python-version`) y las dependencias con versiones fijadas (`pyproject.toml` y `uv.lock`).

```bash
git clone https://github.com/anandagalvez-oss/heart-mlops.git
cd heart-mlops
uv sync
```

Todos los comandos se ejecutan desde la raíz del proyecto. El `Makefile` contiene atajos opcionales equivalentes.

## 3. Comandos

| Paso | Comando | Resultado |
|---|---|---|
| 1. Entrenar | `uv run python -m mlops_course.train` | Modelo y metadatos en `artifacts/`, runs en MLflow y evidencias en `resultados/` |
| 2. Ver experimentos | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` | Interfaz de MLflow en <http://127.0.0.1:5001> |
| 3. Inferencia batch | `uv run python -m mlops_course.predict --input ejemplos/lote_valido.csv --output reports/predicciones.csv` | CSV con `fila`, `probabilidad`, `clase`, `error` y `model_version` |
| 4. API | `uv run uvicorn mlops_course.api:app --host 127.0.0.1 --port 8000` | Documentación interactiva en <http://127.0.0.1:8000/docs> |
| 5. Drift (control) | `uv run python -m mlops_course.monitoring simular --escenario estable` y después `uv run python -m mlops_course.monitoring informe` | `resultados/drift_estable.html` y `.json` |
| 6. Drift (cambio) | `uv run python -m mlops_course.monitoring simular --escenario cambio` y después `uv run python -m mlops_course.monitoring informe` | `resultados/drift_cambio.html` y `.json` |
| 7. Tests | `uv run pytest` | 14 comprobaciones automatizadas |
| Estilo | `uv run ruff check .` | Revisión de estilo del código |

El paso 1 debe ejecutarse antes que los demás. El modelo no se guarda en Git (`artifacts/` está en `.gitignore`), sino que se regenera de forma reproducible con ese comando: con los mismos datos, código y semilla se obtienen siempre los mismos resultados.

Cada entrenamiento registra una nueva versión del modelo en MLflow (`heart-disease-v1`, `v2`...). Desde una copia limpia, la primera ejecución genera `heart-disease-v1`, que es la versión utilizada en esta memoria.

## 4. Estructura

```text
├── configs/dev.yaml          # parámetros, rutas y experimentos (sin secretos)
├── data/alt/                 # CSV oficial, metadatos (hash) y diccionario
├── docs/img/                 # capturas de pantalla de esta memoria
├── ejemplos/                 # entradas válidas e inválidas para batch y API
├── notebooks/                # EDA
├── resultados/               # evidencias versionadas: experimentos, métricas, gráficos y drift
├── src/mlops_course/
│   ├── config.py             # carga de configs/<APP_ENV>.yaml
│   ├── data.py               # carga, validación de columnas, duplicados y partición
│   ├── models.py             # pipeline: imputación + escalado/one-hot + clasificador
│   ├── train.py              # validación cruzada, MLflow, registro CSV, test y metadatos
│   ├── schemas.py            # contrato de entrada y salida (Pydantic)
│   ├── predict.py            # carga del modelo, batch y registro de inferencia
│   ├── api.py                # FastAPI: GET /health y POST /predict
│   ├── monitoring.py         # simulación de drift e informe con Evidently
│   └── visualization.py      # gráficos auxiliares de clase (Plotly)
└── tests/test_proyecto.py    # comprobaciones automatizadas
```

Se generan localmente y no se suben a Git: `artifacts/`, `reports/`, `logs/`, `mlflow.db`, `mlruns/` y `data/monitoring/`.

---

## 5. Experimentación y resultados

### Pipeline

Preprocesamiento y modelo se guardan juntos en un único objeto (`models.py`), de modo que el mismo pipeline se usa al entrenar y al predecir:

- **Variables numéricas:** los ausentes se rellenan con la mediana, que no se ve afectada por valores extremos como el colesterol de 564. Después se escalan.
- **Variables categóricas:** los ausentes se rellenan con el valor más frecuente (la moda), porque la media de unos códigos no tendría sentido (la media de `thal` daría 4,7, que no es un código válido). Después se aplica one-hot.
- **Sin fuga de información:** mediana, moda y escalado se calculan solo con los datos de entrenamiento.

### Experimentos

Una baseline y dos familias de modelos, con dos configuraciones cada una (`configs/dev.yaml`):

| Experimento | Configuración | Motivo |
|---|---|---|
| `baseline_dummy` | Predice siempre la clase mayoritaria (sin enfermedad) | Suelo de referencia: cualquier modelo útil debe superarlo |
| `logreg_C1` | Regresión logística, C = 1 | Punto de partida |
| `logreg_C0.1_balanced` | C = 0,1 (más regularización) + `class_weight=balanced` | Modelo más simple para un dataset pequeño y más peso a la clase enferma |
| `rf_200_prof5` | Random Forest, 200 árboles, profundidad máxima 5 | Limitar la profundidad para no memorizar los datos |
| `rf_300_balanced` | 300 árboles, `min_samples_leaf=3`, `balanced` | Otra forma de regularizar + más peso a la clase enferma |

- **Comparación:** validación cruzada estratificada de 5 folds solo dentro de entrenamiento. Las 242 filas se dividen en 5 partes; el modelo se entrena con 4 y se evalúa con la quinta, rotando 5 veces y promediando. El test se usa una única vez, al final.
- **Registro:** cada experimento es un run de MLflow (parámetros, métricas y hash de los datos) y una fila en `resultados/experimentos.csv`. El modelo final se registra en MLflow como `heart-disease`.

![Comparación de runs en MLflow](docs/img/mlflow_runs.png)

### Métrica principal: recall de la clase positiva

| Error | Qué significa | Consecuencia |
|---|---|---|
| Falso negativo (FN) | Una persona enferma clasificada como sana | El más grave: la persona no recibe atención |
| Falso positivo (FP) | Una persona sana clasificada como enferma | Pruebas innecesarias, coste sanitario y preocupación de la persona |

- **Métrica principal:** recall, el porcentaje de casos de enfermedad que el modelo detecta, porque prioriza evitar falsos negativos.
- **Precisión mínima:** un modelo que diera positivo a todo el mundo tendría recall 1 y sería inútil, así que se exige además una precisión ≥ 0,70 (de cada 10 casos marcados como positivos, al menos 7 deben serlo).
- **Regla de selección:** máximo recall en validación cruzada entre los modelos con precisión ≥ 0,70.
- **Métricas secundarias:** precisión, F1 (equilibrio entre recall y precisión), ROC-AUC (capacidad de ordenar a las personas por riesgo, sin depender del umbral) y accuracy.

### Resultados en validación cruzada (entrenamiento, media de 5 folds)

| Experimento | Recall | Precisión | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| baseline_dummy | 0,000 | 0,000 | 0,000 | 0,500 | 0,541 |
| logreg_C1 | 0,783 | 0,877 | 0,825 | 0,903 | 0,847 |
| logreg_C0.1_balanced ✅ | 0,810 | 0,823 | 0,813 | 0,903 | 0,830 |
| rf_200_prof5 | 0,764 | 0,808 | 0,780 | 0,892 | 0,806 |
| rf_300_balanced | 0,774 | 0,775 | 0,770 | 0,902 | 0,789 |

- **Entre familias:** la regresión logística es al menos tan buena como el Random Forest, algo esperable con solo 242 filas. Al ser más simple e interpretable, se prefiere. Ambas tienen un ROC-AUC similar (~0,90): ordenan a las personas por riesgo de forma parecida y se diferencian al aplicar el umbral.
- **Dentro de cada familia:** `class_weight=balanced` sube el recall y baja la precisión. Es el equilibrio entre falsos negativos y falsos positivos.
- **Prudencia:** las diferencias son de 2 a 5 puntos y, con tan pocos datos, parte de ellas puede deberse al azar.

### Evaluación final en test (61 pacientes, umbral 0,5)

| Métrica | logreg_C0.1_balanced | baseline |
|---|---|---|
| Recall | 0,929 | 0,000 |
| Precisión | 0,839 | 0,000 |
| F1 | 0,881 | 0,000 |
| ROC-AUC | 0,965 | 0,500 |
| Accuracy | 0,885 | 0,541 |

| | Predice sin enfermedad | Predice con enfermedad |
|---|---|---|
| Realmente sin enfermedad (33) | TN = 28 | FP = 5 |
| Realmente con enfermedad (28) | FN = 2 | TP = 26 |

El modelo detecta 26 de los 28 casos de enfermedad y genera 5 falsas alarmas. La baseline no detecta a ninguno, aunque su accuracy del 54 % muestra por qué la accuracy no sirve como métrica principal.

| Matriz de confusión | Curva ROC |
|---|---|
| ![Matriz de confusión](resultados/matriz_confusion_test.png) | ![Curva ROC](resultados/curva_roc_test.png) |

### Trazabilidad

`artifacts/metadata.json` relaciona el modelo con:
- su versión (`heart-disease-v1`) y el run de MLflow;
- el experimento elegido, sus parámetros y el umbral;
- el hash de los datos;
- el commit de Git del código (y si había cambios sin confirmar);
- la versión de scikit-learn y las métricas de test.

El run final de MLflow guarda además la configuración completa y los gráficos.

---

## 6. Inferencia y serving

Batch y API cargan el mismo pipeline guardado, sin reentrenar, y validan las entradas con el mismo contrato (`schemas.Paciente`):

- **Códigos admitidos:** los del diccionario (por ejemplo, `cp` solo 1, 2, 3 o 4).
- **Rangos razonables:** en las numéricas (por ejemplo, `age` entre 1 y 120).
- **Ausentes:** `ca` y `thal` admiten vacío, porque el pipeline los imputa.
- **Campos desconocidos:** se rechazan, incluido `target`.

Cada predicción devuelve la clase, la probabilidad de la clase positiva, el umbral y la versión del modelo.

### Batch

```bash
uv run python -m mlops_course.predict --input ejemplos/lote_valido.csv --output reports/predicciones.csv
uv run python -m mlops_course.predict --input ejemplos/lote_con_errores.csv --output reports/pred_errores.csv
```

La salida conserva la correspondencia con la entrada mediante la columna `fila`. Las filas inválidas no detienen el proceso: se mantienen con su mensaje en la columna `error`. Ejemplo con `lote_con_errores.csv` (la fila 3 tiene además `ca` vacío, que se acepta):

```text
 fila probabilidad clase                                           error    model_version
    1        0.898     1                                             NaN heart-disease-v1
    2         None  None                cp: Input should be 1, 2, 3 or 4 heart-disease-v1
    3         None  None age: Input should be greater than or equal to 1 heart-disease-v1
    4         None  None                 thal: Input should be 3, 6 or 7 heart-disease-v1
```

Un CSV con columnas incorrectas (o que incluya `target`) se rechaza con un mensaje que indica qué columnas faltan o sobran.

### API

| Endpoint | Descripción |
|---|---|
| `GET /health` | Estado y versión del modelo cargado |
| `POST /predict` | Predicción para una persona (JSON con las 13 variables) |

![Documentación interactiva de la API](docs/img/api_docs.png)

- **Ejemplo válido** (`ejemplos/paciente_valido.json`), respuesta 200:
  ```json
  {"clase": 0, "probabilidad": 0.4598, "umbral": 0.5, "model_version": "heart-disease-v1"}
  ```
  La probabilidad está cerca del umbral: el modelo no está seguro con esta persona, y por eso se devuelve la probabilidad además de la clase.
- **Ejemplo inválido** (`cp: 9` y campo `target`), respuesta 422 con los campos erróneos:
  ```json
  {"detail": "Entrada no válida",
   "errores": [{"campo": "cp", "mensaje": "Input should be 1, 2, 3 or 4"},
               {"campo": "target", "mensaje": "Extra inputs are not permitted"}]}
  ```
- **Sin modelo disponible:** la API arranca igualmente, `/health` devuelve `"status": "sin_modelo"` y `/predict` responde 503 con la instrucción para entrenar.

### Registro de inferencia

Cada ejecución batch y cada petición a la API añaden una línea a `logs/inferencia.jsonl`. Es un registro de uso del modelo (auditoría), no sirve para reproducirlo: deja constancia de cuándo se ha usado, con qué versión, cuántos registros se han procesado y cuántos errores ha habido. Nunca guarda los valores clínicos de las personas, solo los nombres de los campos erróneos.

```json
{"fecha": "2026-12-06T12:40:00", "origen": "batch", "model_version": "heart-disease-v1", "registros": 4, "errores": 3, "campos_con_error": ["age", "cp", "thal"]}
```

---

## 7. Monitorización y drift

El drift es un cambio en la distribución de los datos de entrada respecto a los datos con los que se entrenó el modelo. No mide si el modelo acierta (para eso harían falta diagnósticos reales), sino si las personas que llegan se parecen a las de entrenamiento.

### Método

- **Referencia:** las 242 filas de entrenamiento.
- **Lote actual:** una copia de las 61 filas de test, sin modificar el CSV original ni el test de evaluación, en dos escenarios:
  - `estable`: sin cambios, como control;
  - `cambio`: edad +10 años y colesterol +40 mg/dl (configurable en `monitorizacion.cambios`), para simular una población más envejecida.
- **Prueba:** Evidently `DataDriftPreset`. Para muestras pequeñas aplica Kolmogorov-Smirnov a las numéricas (compara la forma completa de las distribuciones), chi-cuadrado a las categóricas (compara los recuentos de cada categoría) y Z-test a las binarias. También compara la probabilidad predicha por el modelo.
- **Criterio:** alerta si el p-valor (el "drift score" del informe) es menor que 0,05. El p-valor indica la probabilidad de observar una diferencia así por puro azar si no hubiera ningún cambio real.
- **Atribución:** una alerta se atribuye al cambio si no aparece en el control o si su p-valor es al menos 10 veces menor que en el control.

### Resultados

| Variable | Control (p-valor) | Cambio (p-valor) | Lectura |
|---|---|---|---|
| `age` | 0,812 | 0,000 ⚠️ | Alerta nueva: atribuible al cambio |
| `chol` | 0,045 | 0,003 ⚠️ | Alerta 15 veces más fuerte: atribuible al cambio |
| `restecg` / `ca` / `thal` | 0,000 / 0,013 / 0,031 | igual | Ya aparecen en el control: azar por tamaño de muestra |
| Probabilidad predicha | 0,537 | 0,364 | Sin alerta |

| Control (estable) | Cambio |
|---|---|
| ![Drift escenario estable](docs/img/drift_estable.png) | ![Drift escenario cambio](docs/img/drift_cambio.png) |

Informes completos: `resultados/drift_estable.html` y `resultados/drift_cambio.html` (se abren en el navegador). Resúmenes: los archivos `.json` del mismo nombre.

### Interpretación

- **Qué ha cambiado:** en el control ya aparecen alertas en `chol` (en el límite, p = 0,045), `thal`, `ca` y `restecg`. Se deben al azar: con solo 61 pacientes, diferencias de 2 a 4 personas en categorías poco frecuentes parecen grandes (por ejemplo, `restecg = 1` aparece en 1 persona de entrenamiento y en 3 de test). Al simular el cambio, aparece una alerta nueva y clara en `age` y la de `chol` se refuerza: son las dos alertas atribuibles al cambio.
- **Alcance:** las predicciones apenas cambian. La probabilidad media predicha pasa de 0,51 a 0,53 sin alerta (p = 0,36), y las personas clasificadas como positivas pasan del 50,8 % al 54,1 % (2 de 61). Sin diagnósticos reales del lote actual no se puede medir si el modelo acierta menos: drift no equivale a pérdida de rendimiento. Además, algunos pacientes quedan fuera del rango de edad de entrenamiento (hasta 84 años frente a 77), donde el modelo extrapola.
- **Actuación propuesta:** una alerta no justifica reentrenar automáticamente. Antes hay que:
  1. comprobar que no se trata de un error de captura de datos (unidades, cambios en el sistema);
  2. entender la causa (por ejemplo, pacientes derivados de otros hospitales o centros geriátricos);
  3. obtener diagnósticos reales de una muestra y medir el recall y la precisión.

  Solo si el rendimiento empeora, se reentrenaría con datos antiguos y nuevos, y el nuevo modelo sustituiría al actual únicamente si mejora sobre los mismos pacientes. Mientras tanto, las personas fuera del rango de entrenamiento se revisarían manualmente.
- **Límites del análisis:** con 61 filas las pruebas son poco sensibles, el chi-cuadrado no es fiable en categorías con menos de 5 casos esperados y, al hacer 14 pruebas con un umbral del 5 %, es esperable alguna falsa alarma. Por eso se compara siempre con un control.

---

## 8. Calidad y comprobaciones

`uv run pytest` ejecuta 14 comprobaciones (`tests/test_proyecto.py`):

- **Datos:** hash correcto y partición estratificada sin solape.
- **Pipeline:** se guarda y recarga con predicciones idénticas, carga con metadatos trazables e imputa los ausentes.
- **Contrato:** rechaza 4 tipos de entradas inválidas (código no admitido, fuera de rango, tipo incorrecto y campo extra).
- **API:** responde a `/health`, a una predicción válida y a una inválida (422 con los campos erróneos).
- **Batch:** conserva las filas, marca los errores y rechaza columnas incorrectas.

Los tests que necesitan el modelo se marcan como *skipped* si aún no se ha entrenado. Parámetros y rutas están en `configs/dev.yaml` (entorno elegido con `APP_ENV`); no hay rutas absolutas ni credenciales en el repositorio.

---

## 9. Decisiones, limitación y siguiente paso

### Decisiones principales

- **Validación:** comparar modelos con validación cruzada dentro de entrenamiento (sin una validación fija, porque solo hay 303 filas) y reservar el test para una única evaluación final.
- **Métrica:** recall como métrica principal, con una precisión mínima de 0,70, por el coste desigual de los errores.
- **Modelo:** regresión logística frente a Random Forest, por igual o mejor rendimiento, más simple e interpretable.
- **Umbral:** mantener 0,5, porque ajustarlo mirando el test haría que su evaluación dejara de ser independiente.
- **Drift:** usar un escenario de control para separar los cambios reales de las falsas alarmas debidas al tamaño de muestra.

### Limitación relevante

El modelo deja escapar 2 de los 28 casos de enfermedad del test (recall 0,93), pero este valor es poco preciso porque se calcula con muy pocos casos:

- **Cada caso pesa mucho:** con 28 casos de enfermedad, cada uno representa 1/28 ≈ 3,6 puntos de recall. Si el modelo hubiera fallado un caso más, el recall bajaría de 0,93 a 0,89; con uno menos, subiría a 0,96.
- **Margen de incertidumbre:** el intervalo de confianza al 95 % es el rango de valores en el que, razonablemente, estaría el recall real si repitiéramos la evaluación con otras personas. Aquí va aproximadamente de 0,77 a 0,98: un rango amplio, que indica que no podemos asegurar con precisión cuántos casos de enfermedad detectaría el modelo en la práctica.
- **Generalización:** el dataset (303 pacientes de Cleveland, 1988) no permite trasladar los resultados a otras poblaciones ni a la práctica clínica actual.

### Siguiente paso: ajustar el umbral de decisión

El modelo calcula una probabilidad para cada paciente y clasifica el caso como positivo si es ≥ 0,5. Ese umbral no es obligatorio: si se baja (por ejemplo, a 0,35), el modelo se vuelve más prudente, detecta más casos de enfermedad (menos falsos negativos) a cambio de más falsas alarmas (más falsos positivos).

No se ha hecho en este proyecto porque elegir el umbral mirando el test sería hacer trampa: el test dejaría de ser una evaluación independiente. Lo correcto sería:

1. Obtener, con validación cruzada dentro de entrenamiento, la probabilidad que el modelo asigna a cada paciente con datos que no ha usado para entrenar.
2. Calcular recall y precisión para varios umbrales (de 0,2 a 0,6). La función `plot_threshold_metrics` de `visualization.py` dibuja esa curva.
3. Elegir el umbral con un criterio fijado de antemano, idealmente junto al personal sanitario, según el coste de cada error. Por ejemplo: el menor umbral que mantenga la precisión ≥ 0,70.
4. Confirmar una sola vez en test y registrar el resultado como una nueva versión del modelo, con el umbral guardado en sus metadatos.

Con una muestra tan pequeña, el umbral elegido también tendría incertidumbre, por lo que convendría revisarlo cuando haya más datos.

---

## 10. Roles

Trabajo individual: Ananda Gálvez González ha realizado el diseño, el código, la experimentación, el análisis de drift, la documentación y la demo. Se parte de la estructura y del código trabajados en las prácticas guiadas de la asignatura (Churn), adaptados a Heart Disease y ampliados según el enunciado del proyecto final.

## Demo

Vídeo (entre 5 y 10 minutos): [(https://1drv.ms/v/c/34beaab47f5b0d13/IQBHp8p3LcRCRrUmhpBP8WtiAYC29L1P9fd8Mc_3i7Dxhso?e=6trJ3g)]


