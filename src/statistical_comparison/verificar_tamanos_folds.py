import pandas as pd


# =========================================================
# CARGAR DATOS
# =========================================================

clinical_df = pd.read_csv(
    "data/statistical_comparison/clinical_common90.csv"
)

folds_df = pd.read_csv(
    "data/statistical_comparison/common_outer_folds.csv"
)


# =========================================================
# CONFIGURACIÓN DE LOS EXPERIMENTOS
# =========================================================

experimentos = {
    "Normal vs Anormal": [
        "Normal",
        "Sincrónico rígido",
        "pobre repertorio motor"
    ],
    "SR vs PR": [
        "Sincrónico rígido",
        "pobre repertorio motor"
    ]
}


# =========================================================
# VERIFICAR CADA EXPERIMENTO
# =========================================================

for nombre, clases in experimentos.items():

    print("\n=======================================")
    print(nombre)
    print("=======================================")

    # Pacientes que pertenecen a las clases del experimento
    pacientes_experimento = set(
        clinical_df[
            clinical_df["Movimiento general 1"].isin(clases)
        ]["Código RN"]
    )

    print(
        f"Pacientes utilizados: "
        f"{len(pacientes_experimento)}"
    )

    print("\nDistribución esperada:")

    total_test = 0

    for fold in sorted(folds_df["fold"].unique()):

        pacientes_test_fold = set(
            folds_df[
                folds_df["fold"] == fold
            ]["patient_id"]
        )

        # Solo los pacientes relevantes para este experimento
        pacientes_test_experimento = (
            pacientes_test_fold
            & pacientes_experimento
        )

        n_test = len(pacientes_test_experimento)
        n_train = len(pacientes_experimento) - n_test

        total_test += n_test

        print(
            f"Fold {fold}: "
            f"{n_train} train, "
            f"{n_test} test"
        )

    print(
        f"\nTotal pacientes test únicos: "
        f"{total_test}"
    )

    # Cada paciente debe aparecer exactamente una vez
    assert total_test == len(pacientes_experimento), (
        "ERROR: no todos los pacientes fueron utilizados "
        "exactamente una vez como test."
    )

    print("✓ Verificación correcta")

import pandas as pd


# =========================================================
# ARCHIVOS DE RESULTADOS
# =========================================================

archivos = [

    # -----------------------------------------------------
    # CLÍNICO
    # -----------------------------------------------------

    "data/statistical_comparison/clinico/clinical_lr_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/clinico/clinical_svm_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/clinico/clinical_lr_sr_vs_pr_nested.csv",
    "data/statistical_comparison/clinico/clinical_svm_sr_vs_pr_nested.csv",

    # -----------------------------------------------------
    # POSE
    # -----------------------------------------------------

    "data/statistical_comparison/pose/pose_lr_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/pose/pose_svm_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/pose/pose_lr_sr_vs_pr_nested.csv",
    "data/statistical_comparison/pose/pose_svm_sr_vs_pr_nested.csv",

    # -----------------------------------------------------
    # HÍBRIDO
    # -----------------------------------------------------

    "data/statistical_comparison/hibrido/hybrid_lr_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/hibrido/hybrid_svm_normal_vs_anormal_nested.csv",
    "data/statistical_comparison/hibrido/hybrid_lr_sr_vs_pr_nested.csv",
    "data/statistical_comparison/hibrido/hybrid_svm_sr_vs_pr_nested.csv",
]


# =========================================================
# VERIFICAR RESULTADOS
# =========================================================

print("\n=======================================")
print("VERIFICACIÓN DE RESULTADOS")
print("=======================================\n")


for archivo in archivos:

    df = pd.read_csv(archivo)

    print("---------------------------------------")
    print(f"Archivo: {archivo}")
    print("---------------------------------------")

    print(
        f"Número de filas: {len(df)}"
    )

    print(
        f"Folds: {sorted(df['Fold'].unique())}"
    )

    print("\nFilas por fold:")

    print(
        df["Fold"]
        .value_counts()
        .sort_index()
    )

    print()