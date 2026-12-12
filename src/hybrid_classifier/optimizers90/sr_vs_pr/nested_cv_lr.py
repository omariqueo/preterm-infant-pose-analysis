import pandas as pd
from sklearn.linear_model import LogisticRegression
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from eval_utils import (
    evaluar_modelo_nested_cv,
    filtrar_clases
)

sys.path.append(str(Path(__file__).resolve().parents[3]))
from statistical_comparison.cargar_folds import cargar_outer_folds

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

df = pd.read_csv("data/statistical_comparison/hybrid_common90.csv")

# =========================================================
# FILTRAR CLASES
# =========================================================

X, y, groups = filtrar_clases(
    df,
    ["sincronico_rigido", "pobre_repertorio"],
    columnas_eliminar=[
        "label",
        "patient_id",
        "video_id",
        "label_clinical",
        "rigid_sync_score",
        "poor_repertoire_score"
    ]
)

print("Pacientes SR/PR:", len(groups.unique()))
print("Pacientes comunes:", len(pd.read_csv(
    "data/statistical_comparison/common_outer_folds.csv"
)["patient_id"].unique()))


# Cargar Outer Folds
outer_folds = cargar_outer_folds(
    "data/statistical_comparison/common_outer_folds.csv", patient_ids=groups.unique()
)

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
    clase_positiva="sincronico_rigido",
    n_splits_outer=5,
    n_splits_inner=5,
    usar_mejor_umbral=True,
    codificar_categoricas=True,
    usar_groups=True,
    outer_folds=outer_folds
)

# =========================================================
# GUARDAR RESULTADOS
# =========================================================

output_dir = Path("data/statistical_comparison/hibrido")
output_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# Resultados por Outer Fold
# ---------------------------------------------------------

resultados_nested.to_csv(
    output_dir / "hybrid_lr_sr_vs_pr_nested.csv",
    index=False
)

# ---------------------------------------------------------
# Resumen final
# ---------------------------------------------------------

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

resumen.to_csv(
    output_dir / "hybrid_lr_sr_vs_pr_resumen.csv"
)

# =========================================================
# MOSTRAR RESULTADOS
# =========================================================

print("\n=======================================")
print("RESULTADOS NESTED CV")
print("=======================================\n")

print(resultados_nested)

print("\n=======================================")
print("RESUMEN")
print("=======================================\n")

print(resumen)

print("\nResultados guardados en:")
print(output_dir)
