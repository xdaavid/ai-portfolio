# AI Portfolio — Machine Learning, Deep Learning y MLOps

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/jupyter-notebooks-orange)
![MLflow](https://img.shields.io/badge/mlflow-experiment%20tracking-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Autor:** David Salvatierra  
**Fecha:** 2026-02-11

## Resumen
Este repositorio recopila y documenta una serie de proyectos de **Inteligencia Artificial** desarrollados como portafolio técnico. El hilo conductor es la construcción de *pipelines* reproducibles: desde **análisis exploratorio** y **preprocesamiento** (tratamiento de faltantes, tipificación y transformación de variables categóricas), pasando por **modelos clásicos** (KNN), un enfoque **interpretable** con **lógica difusa Mamdani**, hasta **Deep Learning** con **seguimiento de experimentos en MLflow**. Además, se incluye un mini-flujo **MLOps** para detección de objetos con **Faster R-CNN** sobre un *subset* de **COCO2017**, integrando una app en **Gradio** para inferencia, recolección de nuevas anotaciones y reentrenamiento.

## Abstract (EN)
This repository consolidates an **AI portfolio** built around reproducible pipelines: exploratory analysis, preprocessing (missing values and categorical encoding), classical ML (KNN), interpretable modeling via a Mamdani fuzzy inference system, and deep learning with MLflow-based experiment tracking. It also includes a small **MLOps loop** for object detection (Faster R-CNN) on a COCO2017 subset with a Gradio app for inference, annotation, and retraining.

## Palabras clave
Machine Learning · Deep Learning · Preprocesamiento · KNN · FIS Mamdani · CIFAR-10 · COCO2017 · Transfer Learning · MLflow · Gradio

## 1. Introducción
El objetivo es presentar un repositorio único (tipo portafolio) con prácticas/proyectos de IA organizados como entregable profesional: **estructura clara**, **documentación por módulo**, y énfasis en **reproducibilidad** y **buenas prácticas** (ignorando datos/modelos pesados, y registrando experimentos cuando aplica).

## 2. Materiales y métodos
- **Lenguaje/Entorno:** Python (Jupyter Notebooks) y, para el módulo difuso, guía compatible con MATLAB.
- **Modelado clásico:** scikit-learn (pipelines, transformaciones, evaluación).
- **Deep Learning:** TensorFlow/Keras (CIFAR-10) y PyTorch/Torchvision (detección de objetos).
- **Experiment tracking:** MLflow (métricas, parámetros y artefactos).
- **Prototipado de aplicación:** Gradio (inferencia + etiquetado + reentreno).

## 3. Proyectos incluidos
| ID | Proyecto | Enfoque |
|---|---|---|
| 01 | Heart Disease EDA | Limpieza + análisis exploratorio del dataset Cleveland |
| 02 | Encoding + KNN | Transformación de categóricas y clasificación con KNN |
| 03 | Case study (HTML) | Evidencia (export) de un cuaderno tipo examen/caso |
| 04 | Fuzzy Logic (Mamdani) | Sistema interpretable y comparación con ML |
| 05 | CIFAR-10 + MLflow | CNN en TensorFlow y tracking de experimentos |
| 06 | COCO subset + MLOps | Transfer learning (Faster R-CNN) + MLflow + app Gradio |

## 4. Estructura del repositorio
```text
.
├─ projects/
│  ├─ 01-heart-disease-eda/
│  ├─ 02-categorical-encoding-knn/
│  ├─ 03-exam-case-study/
│  ├─ 04-fuzzy-logic-heart-mamdani/
│  ├─ 05-cifar10-mlflow/
│  └─ 06-coco-transferlearning-mlops/
└─ assets/
```

## 5. Resultados (resumen)
Los resultados y figuras se documentan dentro de los notebooks. En particular:
- Los módulos clásicos priorizan **pipelines reproducibles** y evaluación consistente.
- CIFAR-10 y COCO incluyen **tracking con MLflow** para comparar corridas.
- El proyecto COCO integra un flujo tipo **active learning** (datos nuevos → reentreno → modelo activo).

## 6. Reproducibilidad
- Cada carpeta en `projects/` incluye:
  - `README.md` (objetivo, contenido, pasos de ejecución)
  - `requirements.txt` (dependencias del proyecto)
- Por buenas prácticas, **datasets, modelos y logs** se mantienen fuera del control de versiones (ver `.gitignore`).

### Guía rápida
```bash
# 1) Entrar al proyecto
cd projects/05-cifar10-mlflow

# 2) Instalar dependencias
pip install -r requirements.txt

# 3) Ejecutar
jupyter notebook
```

## 7. Conclusiones
El repositorio evidencia un progreso incremental desde preparación de datos y ML clásico hacia DL y prácticas MLOps (experiment tracking + bucles de reentrenamiento), manteniendo documentación y estructura aptas para entrega y mantenimiento.

## 8. Referencias (recursos base)
- UCI Machine Learning Repository — Heart Disease (Cleveland).
- TensorFlow Datasets — CIFAR-10.
- COCO Dataset — COCO 2017.
- MLflow — Experiment Tracking.
- Torchvision — Detection Models (Faster R-CNN).

## 9. Licencia y citación
- **Licencia:** MIT (ver `LICENSE`).
- **Citación:** ver `CITATION.cff` o cita este repositorio y el submódulo específico.
