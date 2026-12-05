# Heart Disease MLOps

Proyecto final de la asignatura Introduccion al MLOps (PontIA). Autora: Ananda Galvez Gonzalez.

## Datos y EDA

- **Fuente:** UCI Heart Disease, subconjunto Cleveland (copia docente `cleveland-binary-v1`, licencia CC BY 4.0).
- **Archivo:** `data/alt/heart_disease.csv`
- **SHA-256:** `6d2db9bce9b8181df4f149b4ed34d8873682e093026bcb52e86eae1e8b7fdd58`

Resultados del EDA (`notebooks/alt_heart_disease.ipynb`):

- 303 filas, 13 variables predictoras y `target` (0 = ausencia, 1 = presencia).
- Clases: 164 negativos y 139 positivos (45,9 % positivos), bastante equilibradas.
- Ausentes: 4 en `ca` y 2 en `thal`. Se imputan dentro del pipeline, ajustado solo con train.
- Duplicados: 0. El código lo comprueba antes del split.
- Partición estratificada 80/20 con semilla 42: 242 filas de train y 61 de test, ambas con 45,9 % de positivos.
- Atípicos: `chol` llega a 564 mg/dl (75 % ≤ 275). Se conserva por ser clínicamente posible y no modificar la copia oficial.
- `ca` y `thal` son códigos: se tratan como categóricas.

