import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from eval_utils import (
    evaluar_modelo_cv,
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
# UNIR CLASES "PR" Y "SR" EN UNA CLASE "ANORMAL"
# =========================================================

df_anormal = df.copy()

df_anormal["label"] = df_anormal["label"].replace({
    "pobre_repertorio": "anormal",
    "sincronico_rigido": "anormal"
})

# =========================================================
# PREPARAR X, Y, GROUPS
# =========================================================

X_anormal = df_anormal[feature_cols]

y_anormal = df_anormal["label"]

groups_anormal = df_anormal["patient_id"]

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

svm_linear_model = SVC(
    probability=True,
    random_state=42,
    class_weight="balanced",
    kernel="linear"  # Usar kernel lineal para SVM
)

# =========================================================
# EVALUACIÓN
# =========================================================

# Random Forest

df_rf_anormal, imp_rf_anormal = evaluar_modelo_cv(
    rf_model,        # modelo a evaluar
    X_anormal,            # variables de entrada
    y_anormal,            # etiquetas
    groups_anormal,       # grupos (pacientes)
    feature_cols,    # nombres de variables
    escalar=False,    # RF no necesita escalamiento
    clase_positiva="anormal",
    calcular_importancias=False
)

# Regresión Logística

df_lr_anormal, imp_lr_anormal = evaluar_modelo_cv(
    lr_model,
    X_anormal,
    y_anormal,
    groups_anormal,
    feature_cols,
    escalar=True,
    clase_positiva="anormal",
    calcular_importancias=False
)

# SVM

df_svm_anormal, imp_svm_anormal = evaluar_modelo_cv(
    svm_model,
    X_anormal,
    y_anormal,
    groups_anormal,
    feature_cols,
    escalar=True,     # SVM también suele requerir escalamiento
    clase_positiva="anormal",
    calcular_importancias=False
)

# SVM lineal

df_svm_linear_anormal, imp_svm_linear_anormal = evaluar_modelo_cv(
    svm_linear_model,
    X_anormal,
    y_anormal,
    groups_anormal,
    feature_cols,
    escalar=True,     # SVM también suele requerir escalamiento
    clase_positiva="anormal",
    calcular_importancias=True
)

# Diferenciar nombres de los modelos svm

df_svm_linear_anormal["Modelo"] = "SVM_linear"
df_svm_anormal["Modelo"] = "SVM_rbf"

imp_svm_linear_anormal["modelo"] = "SVM_linear"
imp_svm_anormal["modelo"] = "SVM_rbf"

# =========================================================
# GENERAR REPORTE
# =========================================================

df_total, df_resumen, imp_resumen = generar_reporte_experimento(
    resultados=[
        df_rf_anormal,
        df_lr_anormal,
        df_svm_anormal,
        df_svm_linear_anormal
    ],
    importancias=[
        imp_rf_anormal,
        imp_lr_anormal,
        imp_svm_anormal,
        imp_svm_linear_anormal
    ],
    nombre_experimento="linearity",
    generar_csv_importancias=False
)
