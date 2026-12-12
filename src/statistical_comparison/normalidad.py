import pandas as pd
from pathlib import Path
from scipy.stats import shapiro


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

    columnas_requeridas = {
        "Fold",
        "AUC"
    }

    if not columnas_requeridas.issubset(df.columns):

        raise ValueError(
            f"\nEl archivo {path} "
            f"no contiene las columnas requeridas: "
            f"{columnas_requeridas}"
        )

    df = df.sort_values("Fold")

    # Verificar un AUC por fold
    if df["Fold"].duplicated().any():

        raise ValueError(
            f"\nEl archivo {path} "
            "contiene más de un resultado para algún Fold."
        )

    return df[["Fold", "AUC"]].copy()


# =========================================================
# OBTENER DIFERENCIAS ENTRE DOS MODALIDADES
# =========================================================

def obtener_diferencias(
    path_a,
    path_b
):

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
            "Se esperaban 5 folds, pero se encontraron "
            f"{len(df)}."
        )

    diferencias = (
        df["AUC_A"] - df["AUC_B"]
    )

    return diferencias


# =========================================================
# SHAPIRO-WILK
# =========================================================

def shapiro_diferencias(
    experimento,
    nombre_a,
    path_a,
    nombre_b,
    path_b
):

    diferencias = obtener_diferencias(
        path_a,
        path_b
    )

    W, p_value = shapiro(
        diferencias
    )

    normal = p_value > ALPHA

    return {

        "Experimento":
            experimento,

        "Comparación":
            f"{nombre_a} vs {nombre_b}",

        "Diferencias":
            diferencias.tolist(),

        "W":
            W,

        "p-value":
            p_value,

        "Normalidad (α=0.05)":
            normal
    }


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

if __name__ == "__main__":

    resultados = []


    for experimento, archivos in ARCHIVOS.items():

        print("\n")
        print("=" * 70)
        print(experimento)
        print("=" * 70)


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


            resultado = shapiro_diferencias(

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
                "Diferencias por fold:"
            )

            for i, diferencia in enumerate(
                resultado["Diferencias"],
                start=1
            ):

                print(
                    f"  Fold {i}: "
                    f"{diferencia:.4f}"
                )


            print(
                f"W = "
                f"{resultado['W']:.4f}"
            )

            print(
                f"p-value = "
                f"{resultado['p-value']:.4f}"
            )

            print(
                "¿Normalidad no rechazada?: "
                f"{resultado['Normalidad (α=0.05)']}"
            )


    # =====================================================
    # TABLA FINAL
    # =====================================================

    resultados_df = pd.DataFrame(
        resultados
    )


    print("\n\n")
    print("=" * 70)
    print("RESUMEN SHAPIRO-WILK")
    print("=" * 70)

    print(
        resultados_df[
            [
                "Experimento",
                "Comparación",
                "W",
                "p-value",
                "Normalidad (α=0.05)"
            ]
        ].to_string(index=False)
    )


    # =====================================================
    # GUARDAR RESULTADOS
    # =====================================================

    output_path = (
        BASE_DIR
        / "shapiro_normalidad_diferencias.csv"
    )

    resultados_df.to_csv(
        output_path,
        index=False
    )

    print("\nResultados guardados en:")
    print(output_path)