# App (Gradio) — Inferencia + Etiquetado + Reentrenamiento

Esta app implementa una interfaz rápida para:
1) **Inferencia** con el modelo activo (Faster R-CNN).
2) **Etiquetado asistido** sobre imágenes subidas por el usuario.
3) **Reentrenamiento** a partir de nuevos datos guardados en formato COCO (flujo de *active learning* básico).

## Ejecutar
Desde la carpeta del proyecto (`06-coco-transferlearning-mlops/`):

```bash
pip install -r requirements.txt
python app/app.py
```

Gradio mostrará en consola la URL local (por defecto suele ser `http://127.0.0.1:7860`).

## Notas
- Los datos nuevos se guardan en `data/new_uploads/` (ignorado por Git).
- La lógica de reentreno vive en `app/src/retrain.py`.
