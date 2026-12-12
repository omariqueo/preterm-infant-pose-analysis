import pandas as pd

common_patient_ids = set(
    pd.read_csv("pacientes_unicos/pacientes_compartidos.csv")["patient_id"]
)

# print(len(common_patient_ids))

# =========================================================
# CARGAR DATASETS COMPLETOS
# =========================================================

features_df = pd.read_csv("data/features_dataset.csv")
index_df = pd.read_csv("data/dataset_index.csv")
clinical_df = pd.read_csv("data/dataset_clinico_preprocesado.csv")
hybrid_df = pd.read_csv("data/hybrid_dataset.csv")

# =========================================================
# Filtramos los datasets para que tengan solo los 90 pacientes
# =========================================================

clinical_common = clinical_df[
    clinical_df["Código RN"].isin(common_patient_ids)
].copy()

features_common = features_df[
    features_df["patient_id"].isin(common_patient_ids)
].copy()

hybrid_common = hybrid_df[
    hybrid_df["patient_id"].isin(common_patient_ids)
].copy()

# =========================================================
# Verificamos
# =========================================================

print(f"Pacientes comunes: {len(common_patient_ids)}")
print(f"Pacientes clínico: {clinical_common['Código RN'].nunique()}")
print(f"Pacientes pose: {features_common['patient_id'].nunique()}")
print(f"Pacientes híbrido: {hybrid_common['patient_id'].nunique()}")
print(f"Cantidad de videos: {len(features_common)}")

clinical_ids = set(clinical_common["Código RN"])
features_ids = set(features_common["patient_id"])
hybrid_ids = set(hybrid_common["patient_id"])

print(clinical_ids == features_ids)
print(clinical_ids == common_patient_ids)
print(features_ids == common_patient_ids)
print(hybrid_ids == common_patient_ids)
print("Clínico vs Híbrido:", clinical_ids == hybrid_ids)
print("Pose vs Híbrido:", features_ids == hybrid_ids)

# Verificamos que pose e híbrido tengan los mismos videos
pose_videos = set(features_common["video_id"])
hybrid_videos = set(hybrid_common["video_id"])

print("Mismos videos:", pose_videos == hybrid_videos)

# =========================================================
# Guardamos los nuevos datasets
# =========================================================

clinical_common.to_csv(
    "data/statistical_comparison/clinical_common90.csv",
    index=False
)

features_common.to_csv(
    "data/statistical_comparison/features_common90.csv",
    index=False
)

hybrid_common.to_csv(
    "data/statistical_comparison/hybrid_common90.csv",
    index=False
)

import pandas as pd

# ============================================================
# VERIFICACIÓN DE ETIQUETAS ENTRE LOS 3 DATASETS
# ============================================================

# ------------------------------------------------------------
# 1. Normalizar etiquetas del dataset clínico
# ------------------------------------------------------------

label_map = {
    "Normal": "normal",
    "pobre repertorio motor": "pobre_repertorio",
    "Sincrónico rígido": "sincronico_rigido"
}

# Si el dataset clínico todavía usa los nombres originales
if "Código RN" in clinical_common.columns:
    clinical_common = clinical_common.rename(
        columns={
            "Código RN": "patient_id",
            "Movimiento general 1": "label"
        }
    )

if "label" in clinical_common.columns:
    clinical_common["label"] = (
        clinical_common["label"]
        .map(label_map)
        .fillna(clinical_common["label"])
    )


# ------------------------------------------------------------
# 2. Verificar cantidad de pacientes
# ------------------------------------------------------------

clinical_ids = set(clinical_common["patient_id"])
pose_ids = set(features_common["patient_id"])
hybrid_ids = set(hybrid_common["patient_id"])
common_ids = set(common_patient_ids)

print("=" * 70)
print("VERIFICACIÓN DE PACIENTES")
print("=" * 70)

print(f"Pacientes en dataset clínico : {len(clinical_ids)}")
print(f"Pacientes en dataset de pose : {len(pose_ids)}")
print(f"Pacientes en dataset híbrido : {len(hybrid_ids)}")
print(f"Pacientes en conjunto común  : {len(common_ids)}")

assert clinical_ids == pose_ids == hybrid_ids == common_ids

print("\n✓ Los tres datasets contienen exactamente los mismos 90 pacientes.")


# ------------------------------------------------------------
# 3. Verificar que cada paciente tenga una sola etiqueta
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("VERIFICACIÓN DE CONSISTENCIA INTERNA DE ETIQUETAS")
print("=" * 70)

clinical_label_counts = (
    clinical_common
    .groupby("patient_id")["label"]
    .nunique()
)

pose_label_counts = (
    features_common
    .groupby("patient_id")["label"]
    .nunique()
)

hybrid_label_counts = (
    hybrid_common
    .groupby("patient_id")["label"]
    .nunique()
)

print(
    f"Clínico: pacientes con una sola etiqueta = "
    f"{(clinical_label_counts == 1).sum()}/90"
)

print(
    f"Pose:    pacientes con una sola etiqueta = "
    f"{(pose_label_counts == 1).sum()}/90"
)

print(
    f"Híbrido: pacientes con una sola etiqueta = "
    f"{(hybrid_label_counts == 1).sum()}/90"
)

assert clinical_label_counts.max() == 1
assert pose_label_counts.max() == 1
assert hybrid_label_counts.max() == 1

print("\n✓ Cada paciente tiene una única etiqueta en los tres datasets.")


# ------------------------------------------------------------
# 4. Obtener una etiqueta por paciente
# ------------------------------------------------------------

clinical_labels = (
    clinical_common[["patient_id", "label"]]
    .drop_duplicates()
    .rename(columns={"label": "clinical_label"})
)

pose_labels = (
    features_common[["patient_id", "label"]]
    .drop_duplicates()
    .rename(columns={"label": "pose_label"})
)

hybrid_labels = (
    hybrid_common[["patient_id", "label"]]
    .drop_duplicates()
    .rename(columns={"label": "hybrid_label"})
)


# ------------------------------------------------------------
# 5. Construir tabla de comparación
# ------------------------------------------------------------

labels_check = (
    clinical_labels
    .merge(pose_labels, on="patient_id", how="outer")
    .merge(hybrid_labels, on="patient_id", how="outer")
    .sort_values("patient_id")
    .reset_index(drop=True)
)


# ------------------------------------------------------------
# 6. Buscar discrepancias entre modalidades
# ------------------------------------------------------------

discrepancies = labels_check[
    (labels_check["clinical_label"] != labels_check["pose_label"]) |
    (labels_check["clinical_label"] != labels_check["hybrid_label"]) |
    (labels_check["pose_label"] != labels_check["hybrid_label"])
]

print("\n" + "=" * 70)
print("COMPARACIÓN DE ETIQUETAS ENTRE MODALIDADES")
print("=" * 70)

if discrepancies.empty:
    print("✓ No se encontraron discrepancias.")
    print("✓ Las etiquetas de los 90 pacientes coinciden en")
    print("  clínico, pose e híbrido.")
else:
    print(f"⚠ Se encontraron {len(discrepancies)} pacientes con discrepancias:")
    print(discrepancies.to_string(index=False))


# ------------------------------------------------------------
# 7. Distribución de etiquetas
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DISTRIBUCIÓN DE ETIQUETAS")
print("=" * 70)

print("\nDataset clínico:")
print(clinical_labels["clinical_label"].value_counts().sort_index())

print("\nDataset de pose:")
print(pose_labels["pose_label"].value_counts().sort_index())

print("\nDataset híbrido:")
print(hybrid_labels["hybrid_label"].value_counts().sort_index())


# ------------------------------------------------------------
# 8. Verificación final
# ------------------------------------------------------------

assert discrepancies.empty

print("\n" + "=" * 70)
print("RESULTADO FINAL")
print("=" * 70)
print("✓ 90 pacientes comunes verificados.")
print("✓ Mismos pacientes en clínico, pose e híbrido.")
print("✓ Una única etiqueta por paciente en cada modalidad.")
print("✓ Las etiquetas coinciden entre las tres modalidades.")
print("=" * 70)