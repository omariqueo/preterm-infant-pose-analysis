import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from eval_utils import (
    buscar_mejor_umbral,
    buscar_mejores_hiperparametros,
    entrenar_modelo_final,
    evaluar_modelo_cv,
    feature_cols,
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
# CONSTRUCTOR DEL MODELO
# =========================================================

constructor_modelo = lambda solver, penalty, C: LogisticRegression(
    C=C,
    penalty=penalty,
    solver=solver,
    class_weight="balanced",
    random_state=42,
    max_iter=1000
)

# =========================================================
# GRID DE HIPERPARÁMETROS
# =========================================================

param_grid = []

# lbfgs solo admite L2
for C in [0.01, 0.1, 1, 10, 100]:

    param_grid.append({
        "solver": "lbfgs",
        "penalty": "l2",
        "C": C
    })

# liblinear admite L1 y L2
for penalty in ["l1", "l2"]:

    for C in [0.01, 0.1, 1, 10, 100]:

        param_grid.append({
            "solver": "liblinear",
            "penalty": penalty,
            "C": C
        })

selector_grid = [
    5,
    10,
    15,
    20,
    25,
    30,
    34
]

# =========================================================
# FUNCIÓN PRICIPAL
# =========================================================

def buscar_mejor_lr():

    (
        mejor_modelo,
        mejor_selector,
        mejores_parametros,
        mejor_score,
        resultados_busqueda

    ) = buscar_mejores_hiperparametros(
        constructor_modelo=constructor_modelo,
        param_grid=param_grid,
        selector_grid=selector_grid,
        X=X_anormal,
        y=y_anormal,
        groups=groups_anormal,
        feature_cols=feature_cols,
        metrica_objetivo="AUC",
        escalar=True,
        clase_positiva="anormal"
    )

    # -----------------------------------------------
    # Búsqueda del mejor umbral para el modelo final
    # -----------------------------------------------
    print("\nBuscando mejor umbral...")

    # -----------------------------------------------
    # Reconstruir el modelo final con los mejores hiperparámetros
    # -----------------------------------------------
    params_modelo = mejores_parametros.copy()

    k = params_modelo.pop("k")

    modelo = constructor_modelo(**params_modelo)

    selector = SelectKBest(
        score_func=f_classif,
        k=k
    )

    # -----------------------------------------------
    # Obtenemos probabilidades
    # -----------------------------------------------
    _, _, probabilidades_df = evaluar_modelo_cv(
        model=modelo,
        X=X_anormal,
        y=y_anormal,
        groups=groups_anormal,
        feature_cols=feature_cols,
        escalar=True,
        selector=selector,
        clase_positiva="anormal",
        calcular_importancias=False,
        devolver_probabilidades=True
    )

    # -----------------------------------------------
    # Buscarmos el mejor umbral
    # -----------------------------------------------
    mejor_umbral, resultados_umbral = buscar_mejor_umbral(
        probabilidades_df=probabilidades_df,
        clase_positiva="anormal",
        especificidad_minima=0.6
    )

    # -----------------------------------------------
    # Buscamos fila asociada al mejor umbral
    # -----------------------------------------------
    fila_umbral = resultados_umbral.loc[
        resultados_umbral["Threshold"] == mejor_umbral
    ].iloc[0]

    # -----------------------------------------------
    # Entrenamos el modelo final con los mejores hiperparámetros y todos los datos
    # -----------------------------------------------
    (
        modelo_final,
        selector_final,
        scaler_final,
        variables_finales,
        ranking_variables,
        ranking_variables_seleccionadas
    ) = entrenar_modelo_final(
        constructor_modelo=constructor_modelo,
        mejores_parametros=mejores_parametros,
        X=X_anormal,
        y=y_anormal,
        escalar=True
    )

    print("\n========================================")
    print("CONFIGURACIÓN FINAL")
    print("========================================")

    print("Hiperparámetros:")
    print(mejores_parametros)

    print(f"\nAUC media (CV): {mejor_score:.3f}")

    print(f"\nUmbral óptimo: {mejor_umbral:.3f}")

    print(f"Sensibilidad (CV): {fila_umbral['Sensibilidad']:.3f}")

    print(f"Especificidad (CV): {fila_umbral['Especificidad']:.3f}")

    print("\nVariables seleccionadas:")

    print("\nVariables seleccionadas:")

    print(ranking_variables_seleccionadas)

    ranking_variables_seleccionadas.to_csv(
        "data/resultados/pose/ranking_variables_lr_anormal_vs_normal.csv",
        index=False
    )

    print("\nTop 10 configuraciones (previo al ajuste de umbral)")
    print(
        resultados_busqueda
        .sort_values("score", ascending=False)
        .head(10)
    )

if __name__ == "__main__":
    buscar_mejor_lr()