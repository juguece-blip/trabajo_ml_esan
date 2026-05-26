# Databricks notebook source

# COMMAND ----------
# MAGIC %run ./02_entrenamiento_modelos

# COMMAND ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import shap
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics         import (roc_curve, auc, precision_recall_curve,
                                      average_precision_score, confusion_matrix,
                                      classification_report, brier_score_loss,
                                      f1_score)
from sklearn.calibration     import calibration_curve, CalibratedClassifierCV

PALETTE    = ["#2563EB","#DC2626","#16A34A","#D97706","#7C3AED"]
PLOTS_DIR  = VOLUME_PATH.rsplit("/",1)[0] + "/graficos"
import os; os.makedirs(PLOTS_DIR, exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
print(f"✅ Módulo 3 listo — gráficos en: {PLOTS_DIR}")

# COMMAND ----------
# Cross-validation 5-fold (XGBoost)
cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
scoring = ["roc_auc","average_precision","f1","accuracy","recall","precision"]

res = cross_validate(xgb_model, X_train, y_train,
                     cv=cv, scoring=scoring, n_jobs=-1)

print(f"\n📊 CV XGBoost (5 folds)")
print(f"{'Métrica':25s} {'Media':>8s} {'Std':>8s}")
print("-"*44)
cv_results = {}
for m in scoring:
    mean_v = res[f"test_{m}"].mean()
    std_v  = res[f"test_{m}"].std()
    print(f"  {m:23s}: {mean_v:.4f} ± {std_v:.4f}")
    cv_results[m] = {"mean": round(mean_v,4), "std": round(std_v,4)}

# Guardar resultados CV como CSV
cv_df = pd.DataFrame(cv_results).T.reset_index()
cv_df.columns = ["metrica","media","std"]
cv_df.to_csv(f"{PLOTS_DIR}/cv_results.csv", index=False)
print("\n✅ CV completo")

# COMMAND ----------
# Curvas ROC + Precision-Recall + Umbral + Distribución
models_dict = {
    "XGBoost"      : xgb_proba,
    "Random Forest": rf_proba,
    "LightGBM"     : lgb_proba,
    "Logistic Reg.": lr_proba,
    "MLP sklearn"  : keras_proba,
}

fig = plt.figure(figsize=(16,12))
gs  = gridspec.GridSpec(2,2,hspace=0.35,wspace=0.3)
ax_roc = fig.add_subplot(gs[0,0])
ax_pr  = fig.add_subplot(gs[0,1])
ax_thr = fig.add_subplot(gs[1,0])
ax_dis = fig.add_subplot(gs[1,1])

ax_roc.plot([0,1],[0,1],"--",color="grey",lw=1,label="Aleatorio (0.50)")
ax_pr.axhline(y_val.mean(),ls="--",color="grey",lw=1,
              label=f"Referencia ({y_val.mean():.3f})")

best_thr = 0.5
for (name, proba), color in zip(models_dict.items(), PALETTE):
    fpr, tpr, _ = roc_curve(y_val, proba)
    roc_v = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, lw=2, color=color, label=f"{name} ({roc_v:.3f})")

    prec, rec, _ = precision_recall_curve(y_val, proba)
    ap = average_precision_score(y_val, proba)
    ax_pr.plot(rec, prec, lw=2, color=color, label=f"{name} (AP={ap:.3f})")

    if name == "XGBoost":
        thr_arr = np.linspace(0.01, 0.99, 100)
        f1_arr  = [f1_score(y_val,(proba>=t).astype(int),zero_division=0)
                   for t in thr_arr]
        best_thr = float(thr_arr[np.argmax(f1_arr)])
        ax_thr.plot(thr_arr, f1_arr, color=color, lw=2)
        ax_thr.axvline(best_thr, ls="--", color="red",
                       label=f"Óptimo: {best_thr:.3f} (F1={max(f1_arr):.3f})")
        ax_thr.set_xlabel("Umbral"); ax_thr.set_ylabel("F1 Score")
        ax_thr.set_title("Análisis de umbral — XGBoost")
        ax_thr.legend(fontsize=9)

        ax_dis.hist(proba[y_val==0], bins=50, alpha=0.6, color=PALETTE[1],
                    label="Gasto BAJO", density=True)
        ax_dis.hist(proba[y_val==1], bins=50, alpha=0.6, color=PALETTE[2],
                    label="Gasto ALTO", density=True)
        ax_dis.axvline(best_thr, ls="--", color="black",
                       label=f"Umbral={best_thr:.3f}")
        ax_dis.set_xlabel("Probabilidad predicha")
        ax_dis.set_ylabel("Densidad")
        ax_dis.set_title("Distribución de scores por clase")
        ax_dis.legend(fontsize=9)

ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
ax_roc.set_title("Curvas ROC — Comparativa")
ax_roc.legend(fontsize=8, loc="lower right")
ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
ax_pr.set_title("Curvas Precision-Recall")
ax_pr.legend(fontsize=8)
plt.suptitle("Evaluación Comparativa — ETES 2025", fontsize=13, fontweight="bold")
plt.tight_layout()
path_roc = f"{PLOTS_DIR}/roc_pr_curves.png"
plt.savefig(path_roc, dpi=130, bbox_inches="tight")
plt.show()
print(f"✅ Curvas guardadas: {path_roc}")

# COMMAND ----------
# Matriz de confusión con umbral óptimo
BEST_THR = best_thr
y_pred   = (xgb_proba >= BEST_THR).astype(int)
cm       = confusion_matrix(y_val, y_pred)

fig, axes = plt.subplots(1, 2, figsize=(13,5))
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
            xticklabels=["Gasto BAJO","Gasto ALTO"],
            yticklabels=["Gasto BAJO","Gasto ALTO"], ax=axes[0])
axes[0].set_title(f"Matriz de confusión (thr={BEST_THR:.2f})")
axes[0].set_ylabel("Real"); axes[0].set_xlabel("Predicho")

rep    = classification_report(y_val, y_pred,
         target_names=["Gasto BAJO","Gasto ALTO"], output_dict=True)
rep_df = pd.DataFrame(rep).T.drop("accuracy", errors="ignore")
rep_df = rep_df[["precision","recall","f1-score","support"]].round(4)
axes[1].axis("off")
tbl = axes[1].table(cellText=rep_df.values, colLabels=rep_df.columns,
                    rowLabels=rep_df.index, cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.2, 2.0)
axes[1].set_title("Reporte de clasificación")
plt.tight_layout()
path_cm = f"{PLOTS_DIR}/confusion_matrix.png"
plt.savefig(path_cm, dpi=130)
plt.show()

brier = brier_score_loss(y_val, xgb_proba)
print(f"   Brier Score: {brier:.4f}  (0=perfecto, 0.25=aleatorio)")
print(f"✅ Matriz guardada: {path_cm}")

# COMMAND ----------
# SHAP — interpretabilidad XGBoost
print("⚙️  Calculando SHAP values (muestra 2000 filas)…")
X_sample    = X_test[:2000]
explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_sample)

fig, axes = plt.subplots(1, 2, figsize=(16,6))
plt.sca(axes[0])
shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLS,
                  max_display=15, plot_type="bar", show=False)
axes[0].set_title("SHAP — Importancia global")
plt.sca(axes[1])
shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLS,
                  max_display=15, plot_type="dot", show=False)
axes[1].set_title("SHAP — Distribución de impacto")
plt.suptitle("Análisis SHAP — XGBoost ETES 2025", fontsize=13, fontweight="bold")
plt.tight_layout()
path_shap = f"{PLOTS_DIR}/shap_analysis.png"
plt.savefig(path_shap, dpi=130, bbox_inches="tight")
plt.show()
print(f"✅ SHAP guardado: {path_shap}")

# Top 10 features por SHAP
mean_shap   = np.abs(shap_values).mean(axis=0)
top_idx     = np.argsort(mean_shap)[::-1][:10]
top_features = pd.DataFrame({
    "feature"    : [FEATURE_COLS[i] for i in top_idx],
    "shap_medio" : [round(mean_shap[i], 4) for i in top_idx]
})
print("\n🔍 Top 10 features más importantes:")
display(top_features)

# COMMAND ----------
# Curvas de calibración
fig, ax = plt.subplots(figsize=(8,6))
ax.plot([0,1],[0,1],"k--",lw=1.5,label="Perfectamente calibrado")
for (name, proba), color in zip(models_dict.items(), PALETTE):
    prob_true, prob_pred = calibration_curve(y_val, proba, n_bins=12)
    ax.plot(prob_pred, prob_true, marker="o", lw=2, color=color, label=name)
ax.set_xlabel("Probabilidad media predicha")
ax.set_ylabel("Fracción real positivos")
ax.set_title("Curvas de calibración"); ax.legend(fontsize=9); ax.grid(True, alpha=0.4)
plt.tight_layout()
path_cal = f"{PLOTS_DIR}/calibration_curves.png"
plt.savefig(path_cal, dpi=130)
plt.show()

# Calibrar XGBoost
calibrated_xgb = CalibratedClassifierCV(xgb_model, cv="prefit", method="isotonic")
calibrated_xgb.fit(X_val, y_val)
print(f"✅ XGBoost calibrado | Gráfico: {path_cal}")
print("\n✅ Módulo 3 completo — todos los gráficos en:", PLOTS_DIR)
