# 04 — Lógica difusa (FIS Mamdani) para clasificación cardiaca

## Objetivo
Diseñar un **sistema difuso Mamdani** interpretable para clasificar ausencia/presencia de enfermedad cardiaca a partir de variables clínicas (dataset Statlog/Heart), y contrastar su comportamiento con enfoques de ML.

## Contenido
- `fuzzy_mamdani_heart.ipynb` — notebook con descripción del problema, preparación y guía del FIS.

## Cómo ejecutar
1) Instalar dependencias Python (para la parte de preparación/análisis):
```bash
pip install -r requirements.txt
```
2) Abrir el notebook:
```bash
jupyter notebook fuzzy_mamdani_heart.ipynb
```

## Notas
- Para implementar y visualizar el FIS de forma completa se recomienda **MATLAB + Fuzzy Logic Toolbox** (según la guía dentro del notebook).
- El diseño del FIS se enfoca en interpretabilidad (selección de entradas y reglas).
