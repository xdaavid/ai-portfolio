# 06 — Detección de objetos: COCO subset + Transfer Learning + MLOps (MLflow + Gradio)

## Objetivo
Construir un flujo reproducible de **detección de objetos** usando **Torchvision (Faster R-CNN)** sobre un *subset* de **COCO2017**, con **MLflow** para tracking y una app en **Gradio** para inferencia y recolección de nuevos datos para reentrenamiento.

## Contenido
- `notebooks/01_dataset_coco2017_download.ipynb` — estructura base y descarga/validación COCO2017
- `notebooks/02_dataset_prepare_subset_and_dataloaders.ipynb` — creación del subset (1–3 clases) + loaders
- `notebooks/03_train_transferlearning_mlflow.ipynb` — entrenamiento (transfer learning) + MLflow
- `notebooks/04_retrain_from_new_data.ipynb` — inferencia / flujo de reentrenamiento
- `app/app.py` — app Gradio (inferencia + etiquetado) con soporte de reentreno (`app/src/retrain.py`)

## Cómo ejecutar
1) Instalar dependencias:
```bash
pip install -r requirements.txt
```

2) Ejecutar notebooks en orden (recomendado):
```bash
jupyter notebook
```

3) Ejecutar la app:
```bash
python app/app.py
```

4) (Opcional) Abrir MLflow UI:
```bash
mlflow ui
```

## Notas
- Por defecto, `data/`, `models/` y `mlruns/` están **ignorados por Git** (se crean como carpetas vacías con `.gitkeep`).
- Si no tienes GPU, el entrenamiento se ejecuta en CPU (más lento). El notebook está planteado para entrenamientos rápidos sobre subsets.
