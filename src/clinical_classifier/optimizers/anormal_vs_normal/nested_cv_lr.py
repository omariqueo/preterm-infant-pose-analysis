import pandas as pd
from sklearn.linear_model import LogisticRegression
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from eval_utils import (
    evaluar_modelo_nested_cv
)

import warnings

warnings.filterwarnings(
    "ignore",
    message="Found unknown categories.*"
)

warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated.*"
)

feature_cols=None
# =========================================================
# CARGAR DATASET
# =========================================================

df = pd.read_csv("data/dataset_clinico_preprocesado.csv")

# =========================================================
# NORMAL VS ANORMAL
# =========================================================

df["Movimiento general 1"] = df["Movimiento general 1"].replace({
    "pobre repertorio motor": "anormal",
    "Sincrónico rígido": "anormal"
})

# =========================================================
# PREPARAR DATOS
# =========================================================

X = df.drop(columns=["Movimiento general 1", "Código RN"])
y = df["Movimiento general 1"]
groups = df["Código RN"]

# =========================================================
# CONSTRUCTOR DEL MODELO
# =========================================================

constructor_modelo = lambda solver, penalty, C: LogisticRegression(
    solver=solver,
    penalty=penalty,
    C=C,
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

# =========================================================
# GRID DE HIPERPARÁMETROS
# =========================================================

param_grid = []

# lbfgs → solo L2
for C in [0.01, 0.1, 1, 10, 100]:

    param_grid.append({
        "solver": "lbfgs",
        "penalty": "l2",
        "C": C
    })

# liblinear → L1 y L2
for penalty in ["l1", "l2"]:

    for C in [0.01, 0.1, 1, 10, 100]:

        param_grid.append({
            "solver": "liblinear",
            "penalty": penalty,
            "C": C
        })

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
    usar_groups=False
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
