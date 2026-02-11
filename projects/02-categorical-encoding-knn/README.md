# 02 — Transformación de variables categóricas + Clasificación con KNN

## Objetivo
Construir un flujo de preprocesamiento para variables categóricas (codificación ordinal / one-hot), imputación de faltantes y estandarización, integrándolo en un **Pipeline de scikit-learn** para entrenar y evaluar un clasificador **K-Nearest Neighbors (KNN)**.

## Contenido
- `categorical_encoding_knn.ipynb` — notebook con transformaciones, pipeline y evaluación.

## Cómo ejecutar
1) Instalar dependencias:
```bash
pip install -r requirements.txt
```
2) Ejecutar el notebook:
```bash
jupyter notebook categorical_encoding_knn.ipynb
```

## Notas
- Se prioriza el enfoque reproducible con `Pipeline` + `ColumnTransformer`.
- Si el notebook descarga o lee un archivo local, asegúrate de ubicarlo en `data/` (no versionado).
