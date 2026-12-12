import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from eval_utils import (
    evaluar_modelo_cv,
    filtrar_clases,
    feature_cols,
    generar_reporte_experimento
)

# =========================================================
# CARGAR DATASETS
# =========================================================

features_df = pd.read_csv("data/features_dataset.csv")
index_df = pd.read_csv("data/dataset_index.csv")

# =========================================================
# UNIR DATASETS
# =========================================================

df = features_df.merge(
    index_df[["video_id", "patient_id", "label"]],
    on=["video_id", "patient_id", "label"],
    how="inner"
)

# =========================================================
# FILTRAR CLASES
# =========================================================

X_sr, y_sr, groups_sr = filtrar_clases(
    df,
    ["normal", "sincronico_rigido"]
)

# =========================================================
# MODELOS
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced"
)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

svm_model = SVC(
    probability=True,
    random_state=42,
    class_weight="balanced"
)

# =========================================================
# EVALUACIÓN
# =========================================================

# Random Forest

df_rf_sr, imp_rf_sr = evaluar_modelo_cv(
    rf_model,        # modelo a evaluar
    X_sr,            # variables de entrada
    y_sr,            # etiquetas
    groups_sr,       # grupos (pacientes)
    feature_cols,    # nombres de variables
    escalar=False    # RF no necesita escalamiento
)

# Regresión Logística

df_lr_sr, imp_lr_sr = evaluar_modelo_cv(
    lr_model,
    X_sr,
    y_sr,
    groups_sr,
    feature_cols,
    escalar=True
)

# SVM

df_svm_sr, imp_svm_sr = evaluar_modelo_cv(
    svm_model,
    X_sr,
    y_sr,
    groups_sr,
    feature_cols,
    escalar=True     # SVM también suele requerir escalamiento
)

# =========================================================
# GENERAR REPORTE
# =========================================================

df_total, df_resumen, imp_resumen = generar_reporte_experimento(
    resultados=[
        df_rf_sr,
        df_lr_sr,
        df_svm_sr
    ],
    importancias=[
        imp_rf_sr,
        imp_lr_sr,
        imp_svm_sr
    ],
    nombre_experimento="normal_vs_sr"
)
