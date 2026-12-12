from sklearn.model_selection import StratifiedGroupKFold
import pandas as pd

clinical_common = pd.read_csv("data/statistical_comparison/clinical_common90.csv")
features_common = pd.read_csv("data/statistical_comparison/features_common90.csv")

def generar_outer_folds_comunes(
    df,
    patient_col="patient_id",
    label_col="label",
    n_splits=5,
    random_state=42
):
    """
    Genera los mismos outer folds a nivel de paciente
    para ser utilizados por las tres modalidades.
    """

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    X_dummy = df.drop(columns=[patient_col, label_col])
    y = df[label_col]
    groups = df[patient_col]

    outer_folds = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X_dummy, y, groups),
        1
    ):

        train_patients = (
            df.iloc[train_idx][patient_col]
            .tolist()
        )

        test_patients = (
            df.iloc[test_idx][patient_col]
            .tolist()
        )

        outer_folds.append({
            "fold": fold,
            "train_patients": train_patients,
            "test_patients": test_patients
        })

    return outer_folds

# Ejecutamos
outer_folds = generar_outer_folds_comunes(
    clinical_common,
    patient_col="Código RN",
    label_col="Movimiento general 1",
    n_splits=10,
    random_state=42
)

# # Verificamos los folds
# for fold in outer_folds:
#     print(
#         f"Fold {fold['fold']}: "
#         f"{len(fold['train_patients'])} pacientes train, "
#         f"{len(fold['test_patients'])} pacientes test"
#     )

# # Comprobamos que no hayan pacientes repetidos
# todos_test = []

# for fold in outer_folds:
#     todos_test.extend(fold["test_patients"])

# print(f"Pacientes evaluados en total: {len(todos_test)}")
# print(f"Pacientes únicos evaluados: {len(set(todos_test))}")

# assert len(todos_test) == 90
# assert len(set(todos_test)) == 90

# # Comprobamos distribución de clases
# for fold in outer_folds:

#     test_labels = clinical_common[
#         clinical_common["Código RN"].isin(
#             fold["test_patients"]
#         )
#     ]["Movimiento general 1"]

#     print(
#         f"\nFold {fold['fold']} - distribución test:"
#     )

#     print(test_labels.value_counts())


# ============================================================
# 3. VERIFICACIÓN GENERAL DE LOS FOLDS
# ============================================================

print("=" * 70)
print("VERIFICACIÓN DE OUTER FOLDS")
print("=" * 70)

print(f"Número de folds: {len(outer_folds)}")
print(f"Número total de pacientes: {clinical_common['Código RN'].nunique()}")

assert len(outer_folds) == 10
assert clinical_common["Código RN"].nunique() == 90


# ============================================================
# 4. VERIFICAR TAMAÑO DE TRAIN Y TEST
# ============================================================

print("\n" + "-" * 70)
print("TAMAÑO DE LOS FOLDS")
print("-" * 70)

for fold in outer_folds:

    print(
        f"Fold {fold['fold']}: "
        f"{len(fold['train_patients'])} train | "
        f"{len(fold['test_patients'])} test"
    )

    assert (
        len(fold["train_patients"]) +
        len(fold["test_patients"])
        == 90
    )


# ============================================================
# 5. VERIFICAR QUE TRAIN Y TEST NO SE SOLAPEN
# ============================================================

print("\n" + "-" * 70)
print("VERIFICACIÓN DE SOLAPAMIENTO TRAIN / TEST")
print("-" * 70)

for fold in outer_folds:

    train_ids = set(fold["train_patients"])
    test_ids = set(fold["test_patients"])

    overlap = train_ids & test_ids

    print(
        f"Fold {fold['fold']}: "
        f"{len(overlap)} pacientes compartidos"
    )

    assert len(overlap) == 0

print("✓ Ningún paciente aparece simultáneamente en train y test.")


# ============================================================
# 6. VERIFICAR QUE CADA PACIENTE APAREZCA UNA SOLA VEZ
#    COMO TEST
# ============================================================

print("\n" + "-" * 70)
print("VERIFICACIÓN DE PACIENTES EN TEST")
print("-" * 70)

todos_test = []

for fold in outer_folds:
    todos_test.extend(fold["test_patients"])

print(f"Pacientes test contabilizados: {len(todos_test)}")
print(f"Pacientes test únicos:         {len(set(todos_test))}")

assert len(todos_test) == 90
assert len(set(todos_test)) == 90

print("✓ Cada paciente aparece exactamente una vez como test.")


# ============================================================
# 7. VERIFICAR DISTRIBUCIÓN DE CLASES EN CADA FOLD
# ============================================================

print("\n" + "-" * 70)
print("DISTRIBUCIÓN DE CLASES EN TEST")
print("-" * 70)

for fold in outer_folds:

    test_df = clinical_common[
        clinical_common["Código RN"].isin(
            fold["test_patients"]
        )
    ]

    print(f"\nFold {fold['fold']}:")
    print(
        test_df["Movimiento general 1"]
        .value_counts()
        .sort_index()
    )


# ============================================================
# 8. VERIFICAR DISTRIBUCIÓN DE CLASES EN TRAIN
# ============================================================

print("\n" + "-" * 70)
print("DISTRIBUCIÓN DE CLASES EN TRAIN")
print("-" * 70)

for fold in outer_folds:

    train_df = clinical_common[
        clinical_common["Código RN"].isin(
            fold["train_patients"]
        )
    ]

    print(f"\nFold {fold['fold']}:")
    print(
        train_df["Movimiento general 1"]
        .value_counts()
        .sort_index()
    )


# ============================================================
# 9. MOSTRAR LOS PACIENTES DE CADA FOLD
# ============================================================

print("\n" + "=" * 70)
print("PACIENTES DE TEST POR FOLD")
print("=" * 70)

for fold in outer_folds:

    print(f"\nFold {fold['fold']}:")
    print(sorted(fold["test_patients"]))


# ============================================================
# 10. RESULTADO FINAL
# ============================================================

print("\n" + "=" * 70)
print("RESULTADO FINAL")
print("=" * 70)
print("✓ Se generaron 5 outer folds.")
print("✓ Se utilizaron los 90 pacientes.")
print("✓ Train y test no tienen pacientes compartidos.")
print("✓ Cada paciente aparece exactamente una vez como test.")
print("✓ Los folds están estratificados por etiqueta.")
print("=" * 70)

# ============================================================
# 11. GUARDAR LOS FOLDS EN UN CSV (Se guardan solo los pacientes de test, ya que los de train se pueden deducir)
# ============================================================

fold_rows = []

for fold in outer_folds:
    for patient_id in fold["test_patients"]:
        fold_rows.append({
            "fold": fold["fold"],
            "patient_id": patient_id
        })

outer_folds_df = pd.DataFrame(fold_rows)

outer_folds_df.to_csv(
    "data/statistical_comparison/common_outer_folds.csv",
    index=False
)