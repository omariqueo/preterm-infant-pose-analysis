# =========================================================
# DATASET HÍBRIDO (EARLY FUSION)
# Pose + Ficha Clínica
# =========================================================

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import VarianceThreshold

import pandas as pd
import numpy as np
import re

# =========================================================
# CARGAR DATASETS
# =========================================================

features_df = pd.read_csv("data/features_dataset.csv")
index_df = pd.read_csv("data/dataset_index.csv")
clinical_df = pd.read_csv("data/dataset_clinico_preprocesado.csv")


# =========================================================
# NORMALIZAR ETIQUETAS CLÍNICAS
# =========================================================

label_map = {
    "Normal": "normal",
    "pobre repertorio motor": "pobre_repertorio",
    "Sincrónico rígido": "sincronico_rigido"
}

clinical_df["Movimiento general 1"] = (
    clinical_df["Movimiento general 1"]
    .map(label_map)
)

# =========================================================
# RENOMBRAR COLUMNAS CLÍNICAS
# =========================================================

clinical_df = clinical_df.rename(
    columns={
        "Código RN": "patient_id",
        "Movimiento general 1": "label"
    }
)

# =========================================================
# DATASET DE POSES
# =========================================================

df_pose = features_df.merge(
    index_df[["video_id", "patient_id", "label"]],
    on=["video_id", "patient_id", "label"],
    how="inner"
)

# =========================================================
# MERGE POSE + CLÍNICA
# =========================================================

df = df_pose.merge(
    clinical_df,
    on="patient_id",
    how="inner",
    suffixes=("", "_clinical")
)

# =========================================================
# GUARDAR DATASET HÍBRIDO
# =========================================================
pose_ids = set(df_pose["patient_id"].unique())
clinico_ids = set(clinical_df["patient_id"].unique())

interseccion = pose_ids & clinico_ids

print(f"Pacientes pose: {len(pose_ids)}")
print(f"Pacientes clínico: {len(clinico_ids)}")
print(f"Intersección real: {len(interseccion)}")

print(f"Solo pose: {len(pose_ids - clinico_ids)}")
print(f"Solo clínico: {len(clinico_ids - pose_ids)}")

def resumen_pacientes(df, nombre, col_id="patient_id"):
    n_filas = len(df)
    n_pacientes = df[col_id].nunique()

    print(f"=== {nombre} ===")
    print(f"Filas totales: {n_filas}")
    print(f"Pacientes únicos: {n_pacientes}")
    print()

# Resumen de cada modalidad
resumen_pacientes(df_pose, "Pose")
resumen_pacientes(clinical_df, "Clínico")
resumen_pacientes(df, "Híbrido")

import pandas as pd
from pathlib import Path

# -----------------------------
# Configuración
# -----------------------------
COL_ID = "patient_id"
OUT_DIR = Path("pacientes_unicos")
OUT_DIR.mkdir(exist_ok=True)

# -----------------------------
# Normalizar IDs
# -----------------------------
for df in [df_pose, clinical_df, df]:
    df[COL_ID] = df[COL_ID].astype(str).str.strip()

# -----------------------------
# Conjuntos de pacientes
# -----------------------------
pose_ids = set(df_pose[COL_ID].unique())
clinico_ids = set(clinical_df[COL_ID].unique())
hibrido_ids = set(df[COL_ID].unique())

solo_pose = sorted(pose_ids - clinico_ids)
solo_clinico = sorted(clinico_ids - pose_ids)
compartidos = sorted(pose_ids & clinico_ids)

# -----------------------------
# Función para exportar
# -----------------------------
def exportar(ids, nombre):
    df_out = pd.DataFrame({COL_ID: ids})
    ruta = OUT_DIR / f"{nombre}.csv"
    df_out.to_csv(ruta, index=False)
    print(f"Exportado: {ruta} ({len(df_out)} pacientes)")

# -----------------------------
# Exportar CSVs
# -----------------------------
exportar(sorted(pose_ids), "pacientes_pose")
exportar(sorted(clinico_ids), "pacientes_clinico")
exportar(sorted(hibrido_ids), "pacientes_hibrido")

exportar(solo_pose, "pacientes_solo_pose")
exportar(solo_clinico, "pacientes_solo_clinico")
exportar(compartidos, "pacientes_compartidos")

# -----------------------------
# Resumen
# -----------------------------
print("\\n=== RESUMEN ===")
print(f"Pose: {len(pose_ids)} pacientes")
print(f"Clínico: {len(clinico_ids)} pacientes")
print(f"Híbrido: {len(hibrido_ids)} pacientes")
print(f"Compartidos: {len(compartidos)} pacientes")
print(f"Solo pose: {len(solo_pose)} pacientes")
print(f"Solo clínico: {len(solo_clinico)} pacientes")

# Ver cuántas veces aparece cada paciente
conteo = clinical_df["patient_id"].value_counts()

# Filtrar los que aparecen más de una vez
repetidos = conteo[conteo > 1]

print(repetidos)

col = "patient_id"
label_col = "label"  # cambia esto si tu columna tiene otro nombre

# Obtener IDs únicos
ids_pose = set(df_pose[col].astype(str).unique())
ids_clinico = set(clinical_df[col].astype(str).unique())

# Crear diccionarios ID -> label
labels_pose = (
    df_pose[[col, label_col]]
    .drop_duplicates()
    .set_index(col)[label_col]
    .to_dict()
)

labels_clinico = (
    clinical_df[[col, label_col]]
    .drop_duplicates()
    .set_index(col)[label_col]
    .to_dict()
)

# Función para extraer prefijo
def obtener_prefijo(pid):
    match = re.match(r"([A-Za-z]+)", pid)
    return match.group(1) if match else pid

# Crear dataframe con coincidencias por prefijo
resultado = []

for id_pose in ids_pose:
    prefijo_pose = obtener_prefijo(id_pose)
    
    for id_clinico in ids_clinico:
        prefijo_clinico = obtener_prefijo(id_clinico)
        
        if prefijo_pose == prefijo_clinico and id_pose != id_clinico:
            resultado.append({
                "id_pose": id_pose,
                "label_pose": labels_pose.get(id_pose, None),
                "id_clinico": id_clinico,
                "label_clinico": labels_clinico.get(id_clinico, None),
                "prefijo": prefijo_pose
            })

df_candidatos = pd.DataFrame(resultado)
# Ordenar alfabéticamente por prefijo
df_candidatos = df_candidatos.sort_values(by="prefijo").reset_index(drop=True)

# Eliminar duplicados
df_candidatos = df_candidatos.drop_duplicates()

# Exportar
df_candidatos.to_csv("candidatos_mismo_prefijo.csv", index=False)

print(f"Candidatos encontrados: {len(df_candidatos)}")
print(df_candidatos.head(30))

df.to_csv(
    "hybrid_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    f"Dataset híbrido guardado: {df.shape[0]} filas x {df.shape[1]} columnas"
)

# =========================================================
# PACIENTES CON ETIQUETAS DISTINTAS
# =========================================================

if "label_clinical" in df.columns:

    mismatch = df[
        df["label"] != df["label_clinical"]
    ]

    mismatch.to_csv(
        "label_mismatches.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"Filas con etiquetas distintas: {len(mismatch)}"
    )

# =========================================================
# VERIFICAR CONSISTENCIA ETIQUETAS
# =========================================================

if "label_clinical" in df.columns:

    mismatch = df[
        df["label"] != df["label_clinical"]
    ]

    agreement = (
        df["label"] == df["label_clinical"]
    ).mean()

    print(
        f"Concordancia etiquetas: {agreement:.4f}"
    )

    print(
        f"Filas con mismatch: {len(mismatch)}"
    )

    # Guardar para inspección posterior
    mismatch[
        [
            "patient_id",
            "video_id",
            "label",
            "label_clinical"
        ]
    ].to_csv(
        "label_mismatches.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "Se conservarán las etiquetas del dataset de poses."
    )

    # Eliminar la etiqueta clínica para evitar usarla
    # accidentalmente como target
    df = df.drop(
        columns=["label_clinical"]
    )
