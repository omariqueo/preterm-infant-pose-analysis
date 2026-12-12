import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import t
from statsmodels.stats.multitest import multipletests


# =========================================================
# CONFIGURACIÓN
# =========================================================

BASE_DIR = Path("data/statistical_comparison")

ALPHA = 0.05

PATH_FOLDS = (
    BASE_DIR / "common_outer_folds.csv"
)

PATH_CLINICAL = (
    BASE_DIR / "clinical_common90.csv"
)


# =========================================================
# ARCHIVOS DE LOS EXPERIMENTOS
# =========================================================

EXPERIMENTOS = {

    "Normal vs Anormal - LR": {

        "clinical": (
            BASE_DIR
            / "clinico"
            / "clinical_lr_normal_vs_anormal_nested.csv"
        ),

        "pose": (
            BASE_DIR
            / "pose"
            / "pose_lr_normal_vs_anormal_nested.csv"
        ),

        "hybrid": (
            BASE_DIR
            / "hibrido"
            / "hybrid_lr_normal_vs_anormal_nested.csv"
        ),

        "clases": [
            "normal",
            "sincronico_rigido",
            "pobre_repertorio"
        ]
    },


    "Normal vs Anormal - SVM": {

        "clinical": (
            BASE_DIR
            / "clinico"
            / "clinical_svm_normal_vs_anormal_nested.csv"
        ),

        "pose": (
            BASE_DIR
            / "pose"
            / "pose_svm_normal_vs_anormal_nested.csv"
        ),

        "hybrid": (
            BASE_DIR
            / "hibrido"
            / "hybrid_svm_normal_vs_anormal_nested.csv"
        ),

        "clases": [
            "normal",
            "sincronico_rigido",
            "pobre_repertorio"
        ]
    },


    # "SR vs PR - LR": {

    #     "clinical": (
    #         BASE_DIR
    #         / "clinico"
    #         / "clinical_lr_sr_vs_pr_nested.csv"
    #     ),

    #     "pose": (
    #         BASE_DIR
    #         / "pose"
    #         / "pose_lr_sr_vs_pr_nested.csv"
    #     ),

    #     "hybrid": (
    #         BASE_DIR
    #         / "hibrido"
    #         / "hybrid_lr_sr_vs_pr_nested.csv"
    #     ),

    #     "clases": [
    #         "sincronico_rigido",
    #         "pobre_repertorio"
    #     ]
    # },


    # "SR vs PR - SVM": {

    #     "clinical": (
    #         BASE_DIR
    #         / "clinico"
    #         / "clinical_svm_sr_vs_pr_nested.csv"
    #     ),

    #     "pose": (
    #         BASE_DIR
    #         / "pose"
    #         / "pose_svm_sr_vs_pr_nested.csv"
    #     ),

    #     "hybrid": (
    #         BASE_DIR
    #         / "hibrido"
    #         / "hybrid_svm_sr_vs_pr_nested.csv"
    #     ),

    #     "clases": [
    #         "sincronico_rigido",
    #         "pobre_repertorio"
    #     ]
    # }
}


# =========================================================
# NORMALIZAR ETIQUETAS CLÍNICAS
# =========================================================

LABEL_MAP = {

    "Normal": "normal",

    "pobre repertorio motor":
        "pobre_repertorio",

    "Sincrónico rígido":
        "sincronico_rigido"
}


# =========================================================
# CARGAR PACIENTES DEL DATASET CLÍNICO
# =========================================================

def cargar_dataset_clinico():

    df = pd.read_csv(PATH_CLINICAL)

    df = df.rename(
        columns={
            "Código RN": "patient_id",
            "Movimiento general 1": "label"
        }
    )

    df["label"] = df["label"].map(LABEL_MAP)

    df["patient_id"] = (
        df["patient_id"]
        .astype(str)
        .str.strip()
    )

    return df


# =========================================================
# OBTENER PACIENTES DE UN EXPERIMENTO
# =========================================================

def obtener_patient_ids_experimento(
    df_clinico,
    clases
):

    pacientes = set(
        df_clinico[
            df_clinico["label"].isin(clases)
        ]["patient_id"]
    )

    return pacientes


# =========================================================
# CARGAR OUTER FOLDS
# =========================================================

def cargar_folds(path):

    df = pd.read_csv(path)

    df["patient_id"] = (
        df["patient_id"]
        .astype(str)
        .str.strip()
    )

    df["fold"] = (
        df["fold"]
        .astype(int)
    )

    return df


# =========================================================
# OBTENER TAMAÑOS TRAIN / TEST
# =========================================================

def obtener_tamanos_folds(
    folds_df,
    patient_ids
):

    patient_ids = set(patient_ids)

    resultados = []

    for fold in sorted(
        folds_df["fold"].unique()
    ):

        # -------------------------------------------------
        # Pacientes que pertenecen al test
        # de este fold
        # -------------------------------------------------

        test_patients = set(
            folds_df[
                folds_df["fold"] == fold
            ]["patient_id"]
        )

        # -------------------------------------------------
        # Quedarse solamente con pacientes
        # pertenecientes al experimento actual
        # -------------------------------------------------

        test_patients = (
            test_patients.intersection(
                patient_ids
            )
        )

        # -------------------------------------------------
        # El resto pertenece a train
        # -------------------------------------------------

        train_patients = (
            patient_ids - test_patients
        )

        resultados.append({

            "fold": fold,

            "n_train":
                len(train_patients),

            "n_test":
                len(test_patients),

            "train_patients":
                train_patients,

            "test_patients":
                test_patients
        })


    # -----------------------------------------------------
    # VERIFICACIÓN
    # -----------------------------------------------------

    pacientes_test = set()

    for resultado in resultados:

        pacientes_test.update(
            resultado["test_patients"]
        )

    assert pacientes_test == patient_ids, (
        "No todos los pacientes del experimento "
        "aparecen como test exactamente una vez."
    )

    return resultados


# =========================================================
# CARGAR AUC
# =========================================================

def cargar_auc(path):

    df = pd.read_csv(path)

    columnas_requeridas = {
        "Fold",
        "AUC"
    }

    if not columnas_requeridas.issubset(
        df.columns
    ):

        raise ValueError(
            f"\nEl archivo:\n{path}\n"
            f"debe contener las columnas "
            f"{columnas_requeridas}."
        )

    df = df.sort_values("Fold")

    # -----------------------------------------------------
    # Debe haber un AUC por fold
    # -----------------------------------------------------

    if df["Fold"].duplicated().any():

        raise ValueError(
            f"\nEl archivo {path} contiene "
            "más de un resultado para algún Fold."
        )

    return df[
        ["Fold", "AUC"]
    ].copy()


# =========================================================
# CORRECTED RESAMPLED T-TEST
# NADEAU-BENGIO
# =========================================================

def corrected_resampled_ttest(
    scores_a,
    scores_b,
    ratios_test_train
):

    scores_a = np.asarray(
        scores_a,
        dtype=float
    )

    scores_b = np.asarray(
        scores_b,
        dtype=float
    )

    ratios_test_train = np.asarray(
        ratios_test_train,
        dtype=float
    )


    # -----------------------------------------------------
    # Verificaciones
    # -----------------------------------------------------

    if len(scores_a) != len(scores_b):

        raise ValueError(
            "Los modelos no tienen "
            "la misma cantidad de folds."
        )

    if len(scores_a) != len(
        ratios_test_train
    ):

        raise ValueError(
            "La cantidad de ratios "
            "no coincide con la cantidad de folds."
        )


    # -----------------------------------------------------
    # Diferencias entre modelos
    # -----------------------------------------------------

    diferencias = (
        scores_a - scores_b
    )

    n = len(diferencias)

    diferencia_media = np.mean(
        diferencias
    )


    # -----------------------------------------------------
    # Varianza muestral de las diferencias
    # -----------------------------------------------------

    varianza = np.var(
        diferencias,
        ddof=1
    )


    # -----------------------------------------------------
    # Corrección de Nadeau-Bengio
    #
    # Si los folds tienen tamaños diferentes,
    # utilizamos el promedio de n_test / n_train.
    # -----------------------------------------------------

    ratio_promedio = np.mean(
        ratios_test_train
    )

    factor_correccion = (
        1 / n
        + ratio_promedio
    )

    error_estandar = np.sqrt(
        factor_correccion
        * varianza
    )


    # -----------------------------------------------------
    # Caso especial: diferencias idénticas
    # -----------------------------------------------------

    if error_estandar == 0:

        if diferencia_media == 0:

            return (
                0.0,
                1.0,
                diferencia_media
            )

        else:

            return (
                np.inf,
                0.0,
                diferencia_media
            )


    # -----------------------------------------------------
    # Estadístico t
    # -----------------------------------------------------

    t_stat = (
        diferencia_media
        / error_estandar
    )

    grados_libertad = n - 1


    # -----------------------------------------------------
    # Prueba bilateral
    # -----------------------------------------------------

    p_value = (
        2
        * t.sf(
            np.abs(t_stat),
            grados_libertad
        )
    )


    return (
        t_stat,
        p_value,
        diferencia_media
    )


# =========================================================
# COMPARAR DOS MODALIDADES
# =========================================================

def comparar_modalidades(
    experimento,
    nombre_a,
    path_a,
    nombre_b,
    path_b,
    tamanos_folds
):

    df_a = cargar_auc(path_a)
    df_b = cargar_auc(path_b)


    # -----------------------------------------------------
    # Verificar que tengan los mismos folds
    # -----------------------------------------------------

    folds_a = list(
        df_a["Fold"]
    )

    folds_b = list(
        df_b["Fold"]
    )

    if folds_a != folds_b:

        raise ValueError(
            f"\nLos folds no coinciden:\n"
            f"{nombre_a} vs {nombre_b}\n\n"
            f"{folds_a}\n"
            f"{folds_b}"
        )


    # -----------------------------------------------------
    # Obtener AUC
    # -----------------------------------------------------

    auc_a = (
        df_a["AUC"]
        .to_numpy()
    )

    auc_b = (
        df_b["AUC"]
        .to_numpy()
    )


    # -----------------------------------------------------
    # Obtener ratios n_test / n_train
    # -----------------------------------------------------

    ratios = []

    for fold in folds_a:

        informacion_fold = next(
            item
            for item in tamanos_folds
            if item["fold"] == fold
        )

        n_train = (
            informacion_fold["n_train"]
        )

        n_test = (
            informacion_fold["n_test"]
        )

        ratio = (
            n_test / n_train
        )

        ratios.append(ratio)


    # -----------------------------------------------------
    # Nadeau-Bengio
    # -----------------------------------------------------

    (
        t_stat,
        p_value,
        diferencia_media
    ) = corrected_resampled_ttest(

        scores_a=auc_a,

        scores_b=auc_b,

        ratios_test_train=ratios
    )


    # -----------------------------------------------------
    # Resultado
    # -----------------------------------------------------

    return {

        "Experimento": experimento,

        "Comparación": (
            f"{nombre_a} vs {nombre_b}"
        ),

        "AUC medio A": np.mean(
            auc_a
        ),

        "AUC medio B": np.mean(
            auc_b
        ),

        "Diferencia media AUC":
            diferencia_media,

        "t":
            t_stat,

        "p-value":
            p_value,

        "Significativo (α=0.05)":
            p_value < ALPHA
    }


# =========================================================
# PROGRAMA PRINCIPAL
# =========================================================

if __name__ == "__main__":

    # -----------------------------------------------------
    # Cargar datos
    # -----------------------------------------------------

    df_clinico = (
        cargar_dataset_clinico()
    )

    folds_df = cargar_folds(
        PATH_FOLDS
    )

    resultados = []


    # =====================================================
    # RECORRER LOS 4 EXPERIMENTOS
    # =====================================================

    for experimento, config in (
        EXPERIMENTOS.items()
    ):

        print("\n")
        print("=======================================")
        print(experimento)
        print("=======================================")


        # -------------------------------------------------
        # Obtener pacientes del experimento
        # -------------------------------------------------

        patient_ids = (
            obtener_patient_ids_experimento(
                df_clinico,
                config["clases"]
            )
        )

        print(
            f"Pacientes utilizados: "
            f"{len(patient_ids)}"
        )


        # -------------------------------------------------
        # Obtener tamaños de cada fold
        # -------------------------------------------------

        tamanos_folds = (
            obtener_tamanos_folds(
                folds_df,
                patient_ids
            )
        )


        print("\nDistribución de pacientes:")

        for fold_info in tamanos_folds:

            print(
                f"Fold {fold_info['fold']}: "
                f"{fold_info['n_train']} train, "
                f"{fold_info['n_test']} test"
            )


        # -------------------------------------------------
        # Rutas
        # -------------------------------------------------

        path_clinico = (
            config["clinical"]
        )

        path_pose = (
            config["pose"]
        )

        path_hibrido = (
            config["hybrid"]
        )


        # -------------------------------------------------
        # Verificar archivos
        # -------------------------------------------------

        for path in [
            path_clinico,
            path_pose,
            path_hibrido
        ]:

            if not path.exists():

                raise FileNotFoundError(
                    f"\nNo se encontró:\n{path}"
                )


        # -------------------------------------------------
        # Clínico vs Pose
        # -------------------------------------------------

        resultados.append(
            comparar_modalidades(

                experimento,

                "Clínico",
                path_clinico,

                "Pose",
                path_pose,

                tamanos_folds
            )
        )


        # -------------------------------------------------
        # Clínico vs Híbrido
        # -------------------------------------------------

        resultados.append(
            comparar_modalidades(

                experimento,

                "Clínico",
                path_clinico,

                "Híbrido",
                path_hibrido,

                tamanos_folds
            )
        )


        # -------------------------------------------------
        # Pose vs Híbrido
        # -------------------------------------------------

        resultados.append(
            comparar_modalidades(

                experimento,

                "Pose",
                path_pose,

                "Híbrido",
                path_hibrido,

                tamanos_folds
            )
        )


    # =====================================================
    # DATAFRAME FINAL
    # =====================================================

    resultados_df = pd.DataFrame(
        resultados
    )


    # =====================================================
    # CORRECCIÓN DE HOLM
    #
    # Se aplica por separado dentro de cada experimento.
    #
    # Familia 1:
    #   Normal vs Anormal -> 6 comparaciones
    #
    # Familia 2:
    #   SR vs PR -> 6 comparaciones
    # =====================================================

    resultados_df[
        "p-value (Holm)"
    ] = np.nan

    resultados_df[
        "Significativo (Holm, α=0.05)"
    ] = False


    for experimento in (
        resultados_df["Experimento"].unique()
    ):

        mask = (
            resultados_df["Experimento"]
            == experimento
        )


        pvalues = (
            resultados_df.loc[
                mask,
                "p-value"
            ]
        )


        rechazo, pvalues_holm, _, _ = (
            multipletests(

                pvalues,

                alpha=ALPHA,

                method="holm"
            )
        )


        resultados_df.loc[
            mask,
            "p-value (Holm)"
        ] = pvalues_holm


        resultados_df.loc[
            mask,
            "Significativo (Holm, α=0.05)"
        ] = rechazo


    # =====================================================
    # REDONDEAR
    # =====================================================

    columnas_numericas = [

        "AUC medio A",

        "AUC medio B",

        "Diferencia media AUC",

        "t",

        "p-value",

        "p-value (Holm)"
    ]


    resultados_df[
        columnas_numericas
    ] = (
        resultados_df[
            columnas_numericas
        ].round(4)
    )


    # =====================================================
    # MOSTRAR RESULTADOS
    # =====================================================

    print("\n\n")

    print("=======================================")
    print("COMPARACIÓN ESTADÍSTICA FINAL")
    print("=======================================\n")

    print(
        resultados_df.to_string(
            index=False
        )
    )


    # =====================================================
    # GUARDAR RESULTADOS
    # =====================================================

    output_path = (
        BASE_DIR
        / "comparacion_estadistica.csv"
    )


    resultados_df.to_csv(
        output_path,
        index=False
    )


    # =====================================================
    # GENERAR TABLA LATEX
    # =====================================================

    latex = resultados_df.to_latex(
        index=False,
        escape=True
    )

    print(latex)

    print("\n")

    print("=======================================")
    print("RESULTADOS GUARDADOS")
    print("=======================================\n")

    print(output_path)