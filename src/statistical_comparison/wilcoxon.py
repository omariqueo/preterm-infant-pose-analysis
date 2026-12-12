import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path("data/statistical_comparison")

ALPHA = 0.05


# =========================================================
# ARCHIVOS
# =========================================================

ARCHIVOS = {

    "Normal vs Anormal - LR": {

        "Clínico": (
            BASE_DIR
            / "clinico5folds"
            / "clinical_lr_normal_vs_anormal_nested.csv"
        ),

        "Pose": (
            BASE_DIR
            / "pose5folds"
            / "pose_lr_normal_vs_anormal_nested.csv"
        ),

        "Híbrido": (
            BASE_DIR
            / "hibrido5folds"
            / "hybrid_lr_normal_vs_anormal_nested.csv"
        )
    },

    "Normal vs Anormal - SVM": {

        "Clínico": (
            BASE_DIR
            / "clinico5folds"
            / "clinical_svm_normal_vs_anormal_nested.csv"
        ),

        "Pose": (
            BASE_DIR
            / "pose5folds"
            / "pose_svm_normal_vs_anormal_nested.csv"
        ),

        "Híbrido": (
            BASE_DIR
            / "hibrido5folds"
            / "hybrid_svm_normal_vs_anormal_nested.csv"
        )
    },

    "SR vs PR - LR": {

        "Clínico": (
            BASE_DIR
            / "clinico5folds"
            / "clinical_lr_sr_vs_pr_nested.csv"
        ),

        "Pose": (
            BASE_DIR
            / "pose5folds"
            / "pose_lr_sr_vs_pr_nested.csv"
        ),

        "Híbrido": (
            BASE_DIR
            / "hibrido5folds"
            / "hybrid_lr_sr_vs_pr_nested.csv"
        )
    },

    "SR vs PR - SVM": {

        "Clínico": (
            BASE_DIR
            / "clinico5folds"
            / "clinical_svm_sr_vs_pr_nested.csv"
        ),

        "Pose": (
            BASE_DIR
            / "pose5folds"
            / "pose_svm_sr_vs_pr_nested.csv"
        ),

        "Híbrido": (
            BASE_DIR
            / "hibrido5folds"
            / "hybrid_svm_sr_vs_pr_nested.csv"
        )
    }
}


# =========================================================
# CARGAR AUC
# =========================================================

def cargar_auc(path):

    df = pd.read_csv(path)

    columnas_requeridas = {"Fold", "AUC"}

    if not columnas_requeridas.issubset(df.columns):
        raise ValueError(
            f"El archivo {path} no contiene las columnas "
            f"requeridas: {columnas_requeridas}"
        )

    df = df.sort_values("Fold")

    # Verificar un AUC por fold
    if df["Fold"].duplicated().any():
        raise ValueError(
            f"El archivo {path} contiene más de un resultado "
            "para algún Fold."
        )

    return df[["Fold", "AUC"]].copy()


# =========================================================
# OBTENER AUC EMPAREJADOS
# =========================================================

def obtener_datos_comparacion(path_a, path_b):

    df_a = cargar_auc(path_a)
    df_b = cargar_auc(path_b)

    df = pd.merge(
        df_a,
        df_b,
        on="Fold",
        suffixes=("_A", "_B")
    )

    if len(df) != 5:
        raise ValueError(
            f"Se esperaban 5 folds, pero se encontraron "
            f"{len(df)}."
        )

    # Verificar que los folds sean exactamente los mismos
    if not df["Fold"].equals(df_a["Fold"]):
        raise ValueError(
            "Los folds no coinciden entre los modelos."
        )

    return df


# =========================================================
# TEST DE WILCOXON
# =========================================================

def prueba_wilcoxon(
    experimento,
    nombre_a,
    path_a,
    nombre_b,
    path_b
):

    df = obtener_datos_comparacion(
        path_a,
        path_b
    )

    auc_a = df["AUC_A"]
    auc_b = df["AUC_B"]

    diferencias = auc_a - auc_b

    # -----------------------------------------------------
    # Wilcoxon pareado
    # -----------------------------------------------------

    statistic, p_value = wilcoxon(
        auc_a,
        auc_b,
        zero_method="wilcox",
        alternative="two-sided"
    )

    return {

        "Experimento":
            experimento,

        "Comparación":
            f"{nombre_a} vs {nombre_b}",

        "AUC medio A":
            auc_a.mean(),

        "AUC medio B":
            auc_b.mean(),

        "Diferencia media AUC":
            diferencias.mean(),

        "W":
            statistic,

        "p-value":
            p_value,

        "Diferencias":
            diferencias.tolist()
    }


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

if __name__ == "__main__":

    resultados = []


    # =====================================================
    # WILCOXON
    # =====================================================

    for experimento, archivos in ARCHIVOS.items():

        print("\n")
        print("=" * 80)
        print(experimento)
        print("=" * 80)


        comparaciones = [

            (
                "Clínico",
                archivos["Clínico"],
                "Pose",
                archivos["Pose"]
            ),

            (
                "Clínico",
                archivos["Clínico"],
                "Híbrido",
                archivos["Híbrido"]
            ),

            (
                "Pose",
                archivos["Pose"],
                "Híbrido",
                archivos["Híbrido"]
            )
        ]


        for (
            nombre_a,
            path_a,
            nombre_b,
            path_b
        ) in comparaciones:


            resultado = prueba_wilcoxon(

                experimento,

                nombre_a,
                path_a,

                nombre_b,
                path_b
            )


            resultados.append(resultado)


            print(
                f"\n{resultado['Comparación']}"
            )

            print(
                f"AUC medio {nombre_a}: "
                f"{resultado['AUC medio A']:.4f}"
            )

            print(
                f"AUC medio {nombre_b}: "
                f"{resultado['AUC medio B']:.4f}"
            )

            print(
                f"Δ AUC medio: "
                f"{resultado['Diferencia media AUC']:.4f}"
            )

            print(
                f"Diferencias por fold: "
                f"{[round(x, 4) for x in resultado['Diferencias']]}"
            )

            print(
                f"W = {resultado['W']:.4f}"
            )

            print(
                f"p-value = {resultado['p-value']:.4f}"
            )


    # =====================================================
    # DATAFRAME
    # =====================================================

    resultados_df = pd.DataFrame(resultados)


    # =====================================================
    # CORRECCIÓN DE HOLM
    #
    # Se realiza independientemente para cada experimento.
    #
    # Cada experimento tiene 6 comparaciones:
    #   - 3 comparaciones entre modalidades
    #   - LR y SVM
    # =====================================================

    resultados_df["p-value (Holm)"] = None
    resultados_df["Significativo (Holm, α=0.05)"] = False


    for experimento in resultados_df["Experimento"].unique():

        mask = (
            resultados_df["Experimento"]
            == experimento
        )

        p_values = (
            resultados_df.loc[
                mask,
                "p-value"
            ]
            .astype(float)
            .values
        )


        # Corrección de Holm
        reject, p_adjusted, _, _ = multipletests(
            p_values,
            alpha=ALPHA,
            method="holm"
        )


        resultados_df.loc[
            mask,
            "p-value (Holm)"
        ] = p_adjusted


        resultados_df.loc[
            mask,
            "Significativo (Holm, α=0.05)"
        ] = reject


    # =====================================================
    # MARCAR SIGNIFICANCIA SIN CORRECCIÓN
    # =====================================================

    resultados_df["Significativo (α=0.05)"] = (
        resultados_df["p-value"] < ALPHA
    )


    # =====================================================
    # ORDENAR COLUMNAS
    # =====================================================

    columnas = [

        "Experimento",
        "Comparación",

        "AUC medio A",
        "AUC medio B",

        "Diferencia media AUC",

        "W",

        "p-value",
        "Significativo (α=0.05)",

        "p-value (Holm)",
        "Significativo (Holm, α=0.05)"
    ]


    resultados_df = resultados_df[columnas]


    # =====================================================
    # MOSTRAR RESULTADOS
    # =====================================================

    print("\n\n")
    print("=" * 100)
    print("RESUMEN WILCOXON + CORRECCIÓN DE HOLM")
    print("=" * 100)


    print(
        resultados_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


    # =====================================================
    # GUARDAR RESULTADOS
    # =====================================================

    output_path = (
        BASE_DIR
        / "wilcoxon_comparacion_holm.csv"
    )


    resultados_df.to_csv(
        output_path,
        index=False
    )


    print("\nResultados guardados en:")
    print(output_path)