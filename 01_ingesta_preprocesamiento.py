# Databricks notebook source

# COMMAND ----------
%pip install "numpy==1.24.4" "scikit-learn==1.3.2" "xgboost==1.7.6" "lightgbm==3.3.5" "shap==0.43.0" "openpyxl==3.1.2" -q

# COMMAND ----------
import numpy as np
import sklearn, xgboost, lightgbm, shap, openpyxl
print(f"numpy    : {np.__version__}")
print(f"sklearn  : {sklearn.__version__}")
print(f"xgboost  : {xgboost.__version__}")
print(f"✅ Entorno OK")

# COMMAND ----------
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing      import LabelEncoder, StandardScaler
from sklearn.model_selection    import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ── CONFIGURA ESTA RUTA ──────────────────────────────────────
VOLUME_PATH = "/Volumes/main/default/volumenes/2025-Gastos-ETES.xlsx"
TARGET_COL  = "EJECUTADO"
RANDOM_SEED = 42
# ─────────────────────────────────────────────────────────────
print("✅ Imports OK")

# COMMAND ----------
print(f"📂 Leyendo: {VOLUME_PATH}")
df = pd.read_excel(VOLUME_PATH, engine="openpyxl")
print(f"   Filas: {len(df):,}  |  Columnas: {len(df.columns)}")
display(df.head(3))

# COMMAND ----------
def clean_etes(df):
    df = df.copy()
    int_cols = [
        "ANO_EJE","MES_EJE","GRUPO_ENTIDAD","SEC_EJEC","EJECUTORA",
        "DEPARTAMENTO_EJECUTORA","PROVINCIA_EJECUTORA","DISTRITO_EJECUTORA",
        "SEC_FUNC","PROGRAMA_PPTO","TIPO_ACT_PROY","PRODUCTO_PROYECTO",
        "ACTIVIDAD_ACCION_OBRA","FUNCION","DIVISION_FUNCIONAL",
        "GRUPO_FUNCIONAL","META","FINALIDAD","FUENTE_FINANCIAMIENTO",
        "RUBRO","CATEGORIA_GASTO","TIPO_TRANSACCION","GENERICA",
        "SUBGENERICA","SUBGENERICA_DET","ESPECIFICA","ESPECIFICA_DET"
    ]
    float_cols = ["MONTO_PIA","MONTO_PIM","MONTO_EJECUCION"]

    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    for c in float_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.upper()

    before = len(df)
    df = df.drop_duplicates()
    df = df[df["MES_EJE"] != 0].reset_index(drop=True)
    print(f"   Filas eliminadas: {before - len(df):,}  |  Filas finales: {len(df):,}")
    return df

df_clean = clean_etes(df)

# COMMAND ----------
def feature_engineering(df):
    df = df.copy()

    # Temporales
    df["TRIMESTRE"]   = pd.cut(df["MES_EJE"], bins=[0,3,6,9,12],
                                labels=[1,2,3,4]).astype(int)
    df["SEMESTRE"]    = (df["MES_EJE"] > 6).astype(int) + 1
    df["ES_FIN_ANIO"] = df["MES_EJE"].isin([11,12]).astype(int)

    # Log del monto
    df["LOG_MONTO_EJECUCION"] = np.log1p(df["MONTO_EJECUCION"])

    # Flags categóricos
    df["ES_GASTO_CAPITAL"]   = df["CATEGORIA_GASTO_NOMBRE"].str.contains("CAPITAL",   na=False).astype(int)
    df["ES_GASTO_CORRIENTE"] = df["CATEGORIA_GASTO_NOMBRE"].str.contains("CORRIENTE", na=False).astype(int)
    df["ES_DEUDA"]           = df["CATEGORIA_GASTO_NOMBRE"].str.contains("DEUDA",     na=False).astype(int)

    # Target: gasto ALTO = encima de la mediana global
    mediana = df["MONTO_EJECUCION"].median()
    df[TARGET_COL] = (df["MONTO_EJECUCION"] >= mediana).astype(int)

    # Target encoding por ejecutora
    df["EJEC_RATE_EJECUTORA"] = df.groupby("EJECUTORA")[TARGET_COL].transform("mean")

    # Limpiar infinitos y NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    print(f"   Mediana ejecución: S/ {mediana:,.2f}")
    print(f"   Gasto ALTO (>= mediana): {df[TARGET_COL].mean():.1%}")
    print(f"   Gasto BAJO (<  mediana): {(1-df[TARGET_COL]).mean():.1%}")
    return df

df_feat = feature_engineering(df_clean)
print(f"✅ Features OK — Columnas: {len(df_feat.columns)}")

# COMMAND ----------
# Features a usar en el modelo
NUM_FEATURES = [
    "LOG_MONTO_EJECUCION",
    "ES_GASTO_CAPITAL","ES_GASTO_CORRIENTE","ES_DEUDA",
    "MES_EJE","TRIMESTRE","SEMESTRE","ES_FIN_ANIO",
    "EJEC_RATE_EJECUTORA",
    "FUNCION","DIVISION_FUNCIONAL","GRUPO_FUNCIONAL",
    "GENERICA","SUBGENERICA","ESPECIFICA",
    "CATEGORIA_GASTO","FUENTE_FINANCIAMIENTO","TIPO_ACT_PROY"
]

CAT_ENCODE = [
    "EJECUTORA_NOMBRE","ACTIVIDAD_ACCION_OBRA_NOMBRE",
    "ESPECIFICA_DET_NOMBRE","DEPARTAMENTO_EJECUTORA_NOMBRE"
]

le_dict = {}
for c in CAT_ENCODE:
    if c in df_feat.columns:
        le = LabelEncoder()
        df_feat[f"{c}_enc"] = le.fit_transform(df_feat[c].astype(str))
        le_dict[c] = le

FEATURE_COLS = NUM_FEATURES + [f"{c}_enc" for c in CAT_ENCODE if c in df_feat.columns]
FEATURE_COLS = [c for c in FEATURE_COLS if c in df_feat.columns]

# Rellenar NaN con mediana antes de convertir
X_df = df_feat[FEATURE_COLS].copy()
for c in X_df.columns:
    X_df[c] = X_df[c].fillna(X_df[c].median())

X = X_df.values.astype("float32")
y = df_feat[TARGET_COL].values.astype("float32")

# Split estratificado 70/15/15
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=round(0.15/0.85, 4),
    stratify=y_tmp, random_state=RANDOM_SEED)

# Escalar
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)
N_FEATURES = X_train.shape[1]

for name, Xi, yi in [("Train",X_train,y_train),
                     ("Val",  X_val,  y_val),
                     ("Test", X_test, y_test)]:
    print(f"  {name:5s}: {Xi.shape}  |  Positivos: {yi.mean():.1%}")

cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
CLASS_WEIGHT     = {0: float(cw[0]), 1: float(cw[1])}
SCALE_POS_WEIGHT = float(cw[1] / cw[0])
print(f"\n✅ Módulo 1 completo — scale_pos_weight: {SCALE_POS_WEIGHT:.2f}")
