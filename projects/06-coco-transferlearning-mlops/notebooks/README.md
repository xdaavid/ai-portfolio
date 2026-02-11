# Notebooks

Ejecuta en orden:

1. `01_dataset_coco2017_download.ipynb` — Descarga/validación de COCO2017.
2. `02_dataset_prepare_subset_and_dataloaders.ipynb` — Creación de subset (1–3 clases) y loaders.
3. `03_train_transferlearning_mlflow.ipynb` — Entrenamiento con transfer learning y logging en MLflow.
4. `04_retrain_from_new_data.ipynb` — Inferencia y flujo de reentrenamiento desde datos nuevos.

> Los paths y configuraciones se apoyan en archivos JSON dentro de `app/src/`.
