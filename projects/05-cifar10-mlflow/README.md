# 05 — CIFAR-10: CNN en TensorFlow + tracking con MLflow

## Objetivo
Entrenar un modelo de clasificación de imágenes sobre **CIFAR-10** usando **TensorFlow/Keras**, registrando métricas, parámetros y artefactos con **MLflow** para comparar experimentos.

## Contenido
- `cifar10_mlflow.ipynb` — notebook end-to-end (datos → modelo → evaluación → MLflow).

## Cómo ejecutar
1) Instalar dependencias:
```bash
pip install -r requirements.txt
```
2) Ejecutar el notebook:
```bash
jupyter notebook cifar10_mlflow.ipynb
```
3) (Opcional) Visualizar experimentos en MLflow:
```bash
mlflow ui
```

## Notas
- CIFAR-10 se descarga automáticamente desde TensorFlow.
- Si ejecutas en CPU, el entrenamiento puede tardar más; en GPU se acelera significativamente.
