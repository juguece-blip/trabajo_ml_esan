# Databricks notebook source

# COMMAND ----------
# MAGIC %run ./01_ingesta_preprocesamiento

# COMMAND ----------
# Imports — sin MLflow (no disponible en Free Edition)
import pandas as pd
import numpy as np
import json, pickle, os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble     import RandomForestClassifier
from sklearn.metrics      import (roc_auc_score, accuracy_score,
                                   precision_score, recall_score, f1_score)
import xgboost  as xgb
import lightgbm as lgb

# Carpeta para guardar modelos en el Volume
MODELS_DIR = VOLUME_PATH.rsplit("/", 1)[0] + "/modelos"
os.makedirs(MODELS_DIR, exist_ok=True)
print(f"✅ Imports listos | Modelos se guardarán en: {MODELS_DIR}")

# COMMAND ----------
# Función de evaluación unificada
def evaluate(y_true, y_proba, thr=0.5, name=""):
    y_pred = (y_proba >= thr).astype(int)
    m = {
        "auc"      : round(float(roc_auc_score(y_true, y_proba)), 4),
        "accuracy" : round(float(accuracy_score(y_true, y_pred)),  4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall"   : round(float(recall_score(y_true, y_pred, zero_division=0)),    4),
        "f1"       : round(float(f1_score(y_true, y_pred, zero_division=0)),        4),
    }
    if name:
        print(f"\n📊 {name}")
        for k, v in m.items():
            print(f"   {k:12s}: {v:.4f}")
    return m

def save_model(model, name):
    path = f"{MODELS_DIR}/{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"   💾 Guardado: {path}")

# COMMAND ----------
# MODELO 1 — Logistic Regression (baseline)
print("="*50)
print("Entrenando: Logistic Regression")
lr_model = LogisticRegression(
    C=1.0, max_iter=300, class_weight="balanced",
    solver="lbfgs", random_state=RANDOM_SEED, n_jobs=-1
).fit(X_train, y_train)

lr_proba   = lr_model.predict_proba(X_val)[:, 1]
lr_metrics = evaluate(y_val, lr_proba, name="Logistic Regression")
save_model(lr_model, "logistic_regression")

# COMMAND ----------
# MODELO 2 — Random Forest
print("="*50)
print("Entrenando: Random Forest")
rf_model = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_leaf=5,
    max_features="sqrt", class_weight="balanced",
    n_jobs=-1, random_state=RANDOM_SEED
).fit(X_train, y_train)

rf_proba   = rf_model.predict_proba(X_val)[:, 1]
rf_metrics = evaluate(y_val, rf_proba, name="Random Forest")
save_model(rf_model, "random_forest")

# COMMAND ----------
# MODELO 3 — XGBoost ⭐
print("="*50)
print("Entrenando: XGBoost")
xgb_model = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=7,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=SCALE_POS_WEIGHT,
    eval_metric="auc", tree_method="hist",
    n_jobs=-1, random_state=RANDOM_SEED,
    verbosity=0
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    early_stopping_rounds=40,
    verbose=50
)
xgb_proba   = xgb_model.predict_proba(X_val)[:, 1]
xgb_metrics = evaluate(y_val, xgb_proba, name="XGBoost")
save_model(xgb_model, "xgboost")

# COMMAND ----------
# MODELO 4 — LightGBM
print("="*50)
print("Entrenando: LightGBM")
lgb_model = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8,
    class_weight="balanced", n_jobs=-1,
    random_state=RANDOM_SEED, verbose=-1
)
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    callbacks=[lgb.early_stopping(40, verbose=False),
               lgb.log_evaluation(50)]
)
lgb_proba   = lgb_model.predict_proba(X_val)[:, 1]
lgb_metrics = evaluate(y_val, lgb_proba, name="LightGBM")
save_model(lgb_model, "lightgbm")

# COMMAND ----------
# MODELO 5 — Keras MLP
print("="*50)
print("Entrenando: Keras MLP")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks as keras_cb

tf.get_logger().setLevel("ERROR")

inp = keras.Input(shape=(N_FEATURES,))
x   = layers.Dense(256, use_bias=False)(inp)
x   = layers.BatchNormalization()(x)
x   = layers.Activation("relu")(x)
x   = layers.Dropout(0.3)(x)
res = layers.Dense(128, use_bias=False)(x)
x   = layers.Dense(128, use_bias=False)(x)
x   = layers.BatchNormalization()(x)
x   = layers.Activation("relu")(x)
x   = layers.Dropout(0.3)(x)
x   = layers.Add()([x, res])
x   = layers.Dense(64, activation="relu")(x)
out = layers.Dense(1,  activation="sigmoid")(x)

keras_model = keras.Model(inp, out)
keras_model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(name="auc")]
)
keras_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=512, epochs=60,
    class_weight=CLASS_WEIGHT,
    callbacks=[
        keras_cb.EarlyStopping(monitor="val_auc", patience=10,
                               restore_best_weights=True, mode="max"),
        keras_cb.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
    ],
    verbose=1
)
keras_proba   = keras_model.predict(X_val, batch_size=1024).flatten()
keras_metrics = evaluate(y_val, keras_proba, name="Keras MLP")

keras_path = f"{MODELS_DIR}/keras_mlp"
keras_model.save(keras_path)
print(f"   💾 Guardado: {keras_path}")

# COMMAND ----------
# Tabla comparativa final
comparison = pd.DataFrame({
    "Logistic Regression": lr_metrics,
    "Random Forest"      : rf_metrics,
    "XGBoost"            : xgb_metrics,
    "LightGBM"           : lgb_metrics,
    "Keras MLP"          : keras_metrics,
}).T.sort_values("auc", ascending=False).reset_index()
comparison.columns = ["Modelo","AUC","Accuracy","Precision","Recall","F1"]

print("\n🏆 COMPARATIVA DE MODELOS (Validation Set)")
display(comparison)

# Guardar comparativa como CSV
csv_path = VOLUME_PATH.rsplit("/", 1)[0] + "/comparativa_modelos.csv"
comparison.to_csv(csv_path, index=False)
print(f"\n✅ Módulo 2 completo — comparativa guardada en: {csv_path}")
