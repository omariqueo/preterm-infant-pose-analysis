import pandas as pd
from sklearn.svm import SVC
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from eval_utils import (
    evaluar_modelo_nested_cv,
)

import warnings

warnings.filterwarnings(
    "ignore",
    message="Found unknown categories.*"
)

feature_cols=None
# =========================================================
# CARGAR DATASET
# =========================================================

df = pd.read_csv("data/hybrid_dataset.csv")

# =========================================================
# NORMAL VS ANORMAL
# =========================================================

df["label"] = df["label"].replace({
    "pobre_repertorio": "anormal",
    "sincronico_rigido": "anormal"
})

# =========================================================
# PREPARAR DATOS
# =========================================================

X = df.drop(columns=["label", "patient_id", "video_id", "label_clinical", "rigid_sync_score", "poor_repertoire_score"])
y = df["label"]
groups = df["patient_id"]

# =========================================================
# CONSTRUCTOR DEL MODELO
# =========================================================

constructor_modelo = lambda C, kernel, gamma="scale": SVC(
    C=C,
    kernel=kernel,
    gamma=gamma,
    probability=True,
    class_weight="balanced",
    random_state=42
)

# =========================================================
# GRID DE HIPERPARÁMETROS
# =========================================================

param_grid = [
    # Kernel lineal
    *[
        {
            "kernel": "linear",
            "C": C
        }
        for C in [0.01, 0.1, 1, 10, 100]
    ],

    # Kernel RBF
    *[
        {
            "kernel": "rbf",
            "C": C,
            "gamma": gamma
        }
        for C in [0.01, 0.1, 1, 10, 100]
        for gamma in ["scale", "auto", 0.001, 0.01, 0.1, 1]
    ]
]

# =========================================================
# NESTED CROSS VALIDATION
# =========================================================

resultados_nested = evaluar_modelo_nested_cv(
    constructor_modelo=constructor_modelo,
    param_grid=param_grid,
    X=X,
    y=y,
    groups=groups,
    feature_cols=feature_cols,
    metrica_objetivo="AUC",
    escalar=True,
    clase_positiva="anormal",
    n_splits_outer=5,
    n_splits_inner=5,
    usar_mejor_umbral=True,
    codificar_categoricas=True,
    usar_groups=True
)

# =========================================================
# RESULTADOS POR OUTER FOLD
# =========================================================

print("\n=======================================")
print("RESULTADOS NESTED CV")
print("=======================================\n")

print(resultados_nested)

# =========================================================
# RESUMEN FINAL
# =========================================================

resumen = (
    resultados_nested[
        ["AUC", "Sensibilidad", "Especificidad"]
    ]
    .agg(["mean", "std"])
    .T
    .rename(columns={
        "mean": "Promedio",
        "std": "Desviación estándar"
    })
)

print("\n=======================================")
print("RESUMEN")
print("=======================================\n")

print(resumen)