import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from eval_utils import (
    buscar_mejor_umbral,
    buscar_mejores_hiperparametros,
    entrenar_modelo_final,
    evaluar_modelo_cv,
    filtrar_clases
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
# FILTRAR CLASES
# =========================================================

X, y, groups = filtrar_clases(
    df,
    ["Sincrónico rígido", "pobre repertorio motor"],
    label="Movimiento general 1",
    patient_id="Código RN",
    es_df_clinico=True
)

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
        X=X,
        y=y,
        groups=groups,
        feature_cols=feature_cols,
        metrica_objetivo="AUC",
        escalar=True,
        clase_positiva="Sincrónico rígido",
        codificar_categoricas=True,
        usar_groups=False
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
        X=X,
        y=y,
        groups=groups,
        feature_cols=feature_cols,
        escalar=True,
        selector=selector,
        clase_positiva="Sincrónico rígido",
        calcular_importancias=False,
        devolver_probabilidades=True,
        codificar_categoricas=True,
        usar_groups=False
    )

    # -----------------------------------------------
    # Buscarmos el mejor umbral
    # -----------------------------------------------
    mejor_umbral, resultados_umbral = buscar_mejor_umbral(
        probabilidades_df=probabilidades_df,
        clase_positiva="Sincrónico rígido",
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
        X=X,
        y=y,
        escalar=True,
        codificar_categoricas=True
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

    print(ranking_variables_seleccionadas)

    ranking_variables_seleccionadas.to_csv(
        "data/resultados/clinico/ranking_variables_lr_sr_vs_pr.csv",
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