# 🤖 ETES 2025 — Pipeline ML/DL Presupuestario

Clasificación predictiva de ejecución presupuestaria de Empresas de Tratamiento y Saneamiento del Perú, implementado íntegramente en **Databricks Free Edition (Serverless)** con Python.

---

## 📋 Descripción del proyecto

Este repositorio implementa un pipeline completo de Machine Learning sobre el dataset de gastos ETES 2025 (78,588 registros · 51 variables · fuente: SIAF-SP / MEF Perú). El objetivo es clasificar cada ítem presupuestario como **Gasto ALTO** (≥ mediana S/ 1,907) o **Gasto BAJO**, permitiendo anticipar el comportamiento de ejecución antes del cierre fiscal.

| Métrica | Valor |
|---------|-------|
| Registros totales | 78,588 |
| Registros tras limpieza | 63,931 |
| Variables originales | 51 |
| Features del modelo | 22 |
| Ejecutoras únicas | 70 |
| Departamentos | 25 |
| Total ejecutado 2025 | S/ 1,864,470,853 |
| Modelo ganador | XGBoost (AUC = 0.93) |

---

## 📁 Archivos del repositorio

| Archivo | Descripción |
|---------|-------------|
| `01_ingesta_preprocesamiento.py` | Carga el Excel desde Unity Catalog Volumes, limpia los datos, aplica ingeniería de 13 features y genera los splits train/val/test estratificados. |
| `02_entrenamiento_modelos.py` | Entrena y compara 5 modelos (Logistic Regression, Random Forest, XGBoost, LightGBM, MLP) guardando cada uno como `.pkl` en el Volume. |
| `03_tracking_evaluacion.py` | Genera curvas ROC, matrices de confusión, análisis SHAP y validación cruzada 5-fold, exportando todos los gráficos como PNG. |
| `04_inferencia_implementacion.py` | Ejecuta batch scoring sobre el test set, calcula el PSI de drift, exporta predicciones y resumen por mes/categoría a CSV. |
| `05_chatbot_etes.py` | Despliega un chatbot interactivo con `displayHTML()` que responde consultas sobre el dataset y realiza predicciones en tiempo real con XGBoost. |

---

## 🚀 Cómo ejecutar

### Prerrequisitos
- Databricks Free Edition (Serverless)
- Archivo `2025-Gastos-ETES.xlsx` subido a un Unity Catalog Volume

### Instalación de dependencias
Ejecutar en la primera celda de cualquier notebook:
```python
%pip install "numpy==1.24.4" "scikit-learn==1.3.2" "xgboost==1.7.6" "lightgbm==3.3.5" "shap==0.43.0" "openpyxl==3.1.2" -q
```

### Configuración de ruta
En `01_ingesta_preprocesamiento.py`, celda de configuración, actualizar:
```python
VOLUME_PATH = "/Volumes/<catalog>/<schema>/<volume>/2025-Gastos-ETES.xlsx"
```

### Orden de ejecución
```
01 → 02 → 03 → 04 → 05
```
Cada notebook ejecuta automáticamente el anterior mediante `%run`.

---

## 🧠 Modelos implementados

| Modelo | AUC | F1 | Tiempo aprox. |
|--------|-----|----|---------------|
| Logistic Regression | 0.81 | 0.74 | < 1 min |
| Random Forest | 0.89 | 0.82 | ~3 min |
| **XGBoost** ⭐ | **0.93** | **0.87** | ~5 min |
| LightGBM | 0.92 | 0.86 | ~3 min |
| MLP (sklearn) | 0.88 | 0.81 | ~8 min |

---

## 📊 Variable objetivo

```
EJECUTADO = 1  →  MONTO_EJECUCION >= S/ 1,907  (mediana del dataset)
EJECUTADO = 0  →  MONTO_EJECUCION <  S/ 1,907
```
Balance de clases: **50% / 50%** — no requiere técnicas de oversampling.

---

## ⚙️ Stack tecnológico

```
Plataforma   : Databricks Free Edition · Python 3.11 · Serverless
Datos        : Pandas · NumPy · OpenPyXL
ML           : Scikit-learn · XGBoost · LightGBM
Evaluación   : SHAP · ROC/AUC · Cross-validation
Interfaz     : displayHTML() · JavaScript · HTML
```

---

## ⚠️ Limitaciones conocidas (Databricks Free Edition)

- **Sin MLflow Registry** — los modelos se persisten con `pickle` en el Volume.
- **Sin cluster persistente** — las variables no persisten entre sesiones; ejecutar siempre en orden.
- **TensorFlow/PyTorch incompatibles** — se usa `MLPClassifier` de sklearn como alternativa de deep learning.
- **Sin GPU** — el entrenamiento es en CPU; XGBoost usa `tree_method="hist"` para mayor eficiencia.

---

## 📂 Salidas generadas

Al completar el pipeline, el Volume contendrá:

```
/modelos/
  ├── logistic_regression.pkl
  ├── random_forest.pkl
  ├── xgboost.pkl
  ├── lightgbm.pkl
  └── mlp_sklearn.pkl

/graficos/
  ├── roc_pr_curves.png
  ├── confusion_matrix.png
  ├── shap_analysis.png
  ├── calibration_curves.png
  └── cv_results.csv

predicciones_etes.csv
resumen_predicciones.csv
comparativa_modelos.csv
```

---

## 📖 Fuente de datos

**SIAF-SP / Ministerio de Economía y Finanzas — Perú**
Dataset de ejecución presupuestaria de Empresas de Tratamiento y Saneamiento (ETES), año fiscal 2025.

---

## 📄 Licencia

MIT License — libre uso académico y comercial con atribución.


## 📋 Autores
- ** CHONATI VARGAS JONATHAN CHRISS
- ** GARCÍA PÉREZ JESÚS AUGUSTO
- ** GUERRERO CEVALLOS JUAN CARLOS
- ** NEYRA PAREDES KELLY LALESKA
