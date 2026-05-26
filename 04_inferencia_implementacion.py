# Databricks notebook source
# MAGIC %md
# MAGIC # ETES 2025 — Módulo 4: Inferencia e Implementación (Serverless)

# COMMAND ----------

# MAGIC %run ./03_tracking_evaluacion

# COMMAND ----------

import mlflow
import mlflow.pyfunc
import pandas as pd
import numpy as np
from mlflow.tracking import MlflowClient
print("✅ Módulo 4 listo")

# COMMAND ----------

# ============================================================
# CELDA 3 — Cargar modelo desde MLflow Registry
# ============================================================
def load_production_model(registered_name):
    model_uri = f"models:/{registered_name}/latest"
    print(f"📦 Cargando: {model_uri}")
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        print(f"   ✅ Modelo cargado")
        return model
    except Exception as e:
        print(f"   ⚠️  Usando modelo en memoria: {e}")
        return None

prod_model = load_production_model("ETES_XGBoost")

# COMMAND ----------

# ============================================================
# CELDA 4 — Predicción por lotes (batch scoring en Pandas)
# ============================================================
def batch_score(model_sklearn, X_data, df_meta, threshold=0.45):
    """
    Batch scoring sobre un array NumPy.
    Devuelve DataFrame con predicciones y metadatos.
    """
    if model_sklearn is not None:
        try:
            probas = model_sklearn.predict(pd.DataFrame(X_data))
        except Exception:
            probas = xgb_model.predict_proba(X_data)[:,1]
    else:
        probas = xgb_model.predict_proba(X_data)[:,1]

    results = df_meta.copy().reset_index(drop=True)
    results["prob_ejecutado"] = np.round(probas, 4)
    results["prediccion"]     = (probas >= threshold).astype(int)
    results["etiqueta"]       = results["prediccion"].map(
        {1:"EJECUTADO", 0:"NO EJECUTADO"})
    results["confianza"]      = np.where(
        probas >= threshold, probas, 1 - probas).round(4)
    return results

# Aplicar sobre test set
test_meta = df_feat.iloc[-len(X_test):][
    ["MES_EJE","EJECUTORA_NOMBRE","CATEGORIA_GASTO_NOMBRE",
     "MONTO_PIM","MONTO_EJECUCION", TARGET_COL]
].reset_index(drop=True)

df_scored = batch_score(prod_model, X_test, test_meta, threshold=0.45)
print(f"✅ {len(df_scored):,} registros scored")
display(df_scored.head(10))

# COMMAND ----------

# ============================================================
# CELDA 5 — Predicción individual (inferencia online)
# ============================================================
def predict_single(row_dict, threshold=0.45):
    """
    Predicción en tiempo real para un solo registro.
    Útil para APIs REST o validaciones transaccionales.
    """
    pdf = pd.DataFrame([row_dict])

    # Aplicar mismo feature engineering
    eps = 1e-6
    pdf["TRIMESTRE"]          = pd.cut(pdf["MES_EJE"],bins=[0,3,6,9,12],labels=[1,2,3,4]).astype(int)
    pdf["SEMESTRE"]           = pdf["MES_EJE"].apply(lambda m: 1 if m<=6 else 2)
    pdf["ES_FIN_ANIO"]        = pdf["MES_EJE"].isin([11,12]).astype(int)
    pdf["RATIO_EJEC_PIM"]     = 0.0
    pdf["RATIO_PIM_PIA"]      = pdf.get("MONTO_PIM",pd.Series([0])) / (pdf.get("MONTO_PIA",pd.Series([0])) + eps)
    pdf["DIFERENCIA_PIM_PIA"] = pdf.get("MONTO_PIM",0) - pdf.get("MONTO_PIA",0)
    pdf["SIN_PIA"]            = (pdf.get("MONTO_PIA",pd.Series([0])) == 0).astype(int)
    pdf["SIN_PIM"]            = (pdf.get("MONTO_PIM",pd.Series([0])) == 0).astype(int)
    pdf["ES_DEVOLUCION"]      = 0
    pdf["DESBORDE_PRESUPUESTAL"] = 0
    pdf["EJEC_RATE_EJECUTORA"]   = 0.8
    for c in ["MONTO_PIA","MONTO_PIM"]:
        pdf[f"LOG_{c}"] = np.log1p(pdf.get(c, 0))
    pdf["LOG_MONTO_EJECUCION"] = 0.0

    feat_vals = []
    for c in FEATURE_COLS:
        if c in pdf.columns:
            feat_vals.append(float(pdf[c].iloc[0]))
        else:
            feat_vals.append(0.0)

    X_single = scaler.transform([feat_vals])
    proba    = float(xgb_model.predict_proba(X_single)[0,1])
    decision = 1 if proba >= threshold else 0

    return {
        "prob_ejecutado": round(proba, 4),
        "prediccion"    : decision,
        "etiqueta"      : "EJECUTADO" if decision == 1 else "NO EJECUTADO",
        "confianza"     : round(max(proba, 1-proba), 4)
    }

# Ejemplo
ejemplo = {
    "MES_EJE"    : 6,
    "MONTO_PIA"  : 50000,
    "MONTO_PIM"  : 65000,
    "CATEGORIA_GASTO"     : 2,
    "FUENTE_FINANCIAMIENTO": 2,
    "FUNCION"    : 18,
    "GENERICA"   : 3,
    "SUBGENERICA": 2,
    "ESPECIFICA" : 1,
    "DIVISION_FUNCIONAL": 40,
    "GRUPO_FUNCIONAL"   : 88,
}

resultado = predict_single(ejemplo)
print("\n🔮 Predicción individual:")
for k,v in resultado.items():
    print(f"   {k:25s}: {v}")

# COMMAND ----------

# ============================================================
# CELDA 6 — Resumen ejecutivo de predicciones
# ============================================================
summary = (
    df_scored
    .groupby(["MES_EJE","CATEGORIA_GASTO_NOMBRE"])
    .agg(
        total_items    =("prediccion","count"),
        pred_ejecutados=("prediccion","sum"),
        prob_media     =("prob_ejecutado","mean"),
        monto_pim_total=("MONTO_PIM","sum")
    )
    .reset_index()
)
summary["pct_ejecutados"] = (summary["pred_ejecutados"] / summary["total_items"] * 100).round(2)
summary["prob_media"]     = summary["prob_media"].round(3)
summary["monto_pim_total"]= summary["monto_pim_total"].round(0)

print("\n📊 RESUMEN DE PREDICCIONES POR MES Y CATEGORÍA:")
display(summary)

# COMMAND ----------

# ============================================================
# CELDA 7 — Detección de drift (PSI)
# ============================================================
def psi_score(ref, new, n_bins=10):
    """Population Stability Index entre dos arrays."""
    bins = np.quantile(ref, np.linspace(0,1,n_bins+1))
    bins[0]  -= 1e-6
    bins[-1] += 1e-6
    ref_counts = np.histogram(ref, bins=bins)[0] / len(ref)
    new_counts = np.histogram(new, bins=bins)[0] / len(new)
    ref_counts = np.clip(ref_counts, 1e-6, None)
    new_counts = np.clip(new_counts, 1e-6, None)
    return float(np.sum((new_counts - ref_counts) * np.log(new_counts / ref_counts)))

print("\n📊 PSI por feature (Train vs Test):")
psi_results = []
for i, feat in enumerate(FEATURE_COLS):
    p = psi_score(X_train[:,i], X_test[:,i])
    status = "✅ Estable" if p < 0.1 else ("⚠️  Revisar" if p < 0.2 else "🚨 Reentrenar")
    psi_results.append({"feature":feat,"PSI":round(p,4),"status":status})

psi_df = pd.DataFrame(psi_results).sort_values("PSI",ascending=False)
display(psi_df.head(15))

severe = psi_df[psi_df["PSI"]>0.2]
if len(severe):
    print(f"\n🚨 {len(severe)} features con drift severo")
else:
    print("\n✅ Dataset estable — sin drift severo detectado")

# COMMAND ----------

# ============================================================
# CELDA 8 — Guardar predicciones como tabla Delta en el Volumen
# ============================================================
output_path = VOLUME_PATH.rsplit("/",1)[0] + "/predicciones_etes.csv"
df_scored.to_csv(output_path, index=False)
print(f"✅ Predicciones guardadas en: {output_path}")

summary_path = VOLUME_PATH.rsplit("/",1)[0] + "/resumen_predicciones.csv"
summary.to_csv(summary_path, index=False)
print(f"✅ Resumen guardado en: {summary_path}")

print("\n🏁 Pipeline completo finalizado.")
print("   Para conectar a Power BI o Databricks SQL, usa las tablas en el Volume.")
