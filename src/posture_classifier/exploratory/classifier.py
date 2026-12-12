from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

import pandas as pd
import numpy as np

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
# FEATURES Y LABELS
# =========================================================

feature_cols = [

    # -----------------------------------------------------
    # ROTACIÓN
    # -----------------------------------------------------

    "max_rotation",
    "std_rotation",

    # -----------------------------------------------------
    # SINCRONÍA ORIGINAL
    # -----------------------------------------------------

    "leg_sync_corr",
    "leg_sync_diff",
    "leg_sync_angle",

    "arm_sync_corr",
    "arm_sync_diff",
    "arm_sync_angle",

    # -----------------------------------------------------
    # JERK
    # -----------------------------------------------------

    "jerk_left_arm",
    "jerk_right_arm",
    "jerk_left_leg",
    "jerk_right_leg",
    "jerk_mean",
    "jerk_std",
    "jerk_max",

    # -----------------------------------------------------
    # FEATURES GLOBALES
    # -----------------------------------------------------

    "movement_energy",
    "body_activation",
    "complexity",
    "global_synchrony",
    "high_freq_energy",

    # =====================================================
    # NUEVAS FEATURES RODILLAS
    # =====================================================

    # sincronía
    "corr_lr",
    "vel_corr",

    # energía
    "energy_L",
    "energy_R",
    "global_energy",

    # asimetría
    "dominance_ratio",
    "mean_difference",
    "std_difference",

    # levantamiento
    "mean_lift",
    "max_lift",

    # suspensión
    "suspended_ratio",
    "longest_suspension",

    # sincronía rígida
    "rigid_sync_ratio",
    "rigid_sync_persistence",

    # complejidad
    "entropy",

    # amplitud
    "movement_range",

    # scores
    # "rigid_sync_score"
]

X = df[feature_cols]
y = df["label"]

# IMPORTANTÍSIMO:
# groups = pacientes
groups = df["patient_id"]

# =========================================================
# FUNCIÓN DE EVALUACIÓN
# =========================================================

def evaluar_modelo_cv_tabla(
    model,
    X,
    y,
    groups,
    patient_ids,
    escalar=False,
    n_splits=5
):

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    classes = np.unique(y)

    resultados = []

    # =====================================================
    # CROSS VALIDATION
    # =====================================================

    for fold, (train_idx, test_idx) in enumerate(
        sgkf.split(X, y, groups),
        1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        patient_test = patient_ids.iloc[test_idx]

        clf = clone(model)

        # ================================================
        # ESCALADO
        # ================================================

        if escalar:
            scaler = StandardScaler()

            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        # ================================================
        # TRAIN
        # ================================================

        clf.fit(X_train, y_train)

        # ================================================
        # PREDICCIONES POR VIDEO
        # ================================================

        y_pred_video = clf.predict(X_test)
        y_prob_video = clf.predict_proba(X_test)

        # ================================================
        # CREAR DF TEMPORAL
        # ================================================

        temp_df = pd.DataFrame({
            "patient_id": patient_test.values,
            "y_true": y_test.values,
            "y_pred": y_pred_video
        })

        # guardar probabilidades
        for i, clase in enumerate(classes):
            temp_df[f"prob_{clase}"] = y_prob_video[:, i]

        # ================================================
        # AGREGAR POR PACIENTE
        # ================================================

        patient_rows = []

        for patient_id, group_df in temp_df.groupby("patient_id"):

            row = {}

            row["patient_id"] = patient_id

            # etiqueta real
            row["y_true"] = group_df["y_true"].mode()[0]

            # promedio de probabilidades
            mean_probs = []

            for clase in classes:
                mean_prob = group_df[f"prob_{clase}"].mean()
                row[f"prob_{clase}"] = mean_prob
                mean_probs.append(mean_prob)

            # predicción final
            row["y_pred"] = classes[np.argmax(mean_probs)]

            patient_rows.append(row)

        patient_df = pd.DataFrame(patient_rows)

        # ================================================
        # MÉTRICAS
        # ================================================

        y_true_patient = patient_df["y_true"]
        y_pred_patient = patient_df["y_pred"]

        y_prob_patient = patient_df[
            [f"prob_{c}" for c in classes]
        ].values

        y_true_bin = label_binarize(
            y_true_patient,
            classes=classes
        )

        for i, clase in enumerate(classes):

            # --------------------------------------------
            # AUC
            # --------------------------------------------

            fpr, tpr, _ = roc_curve(
                y_true_bin[:, i],
                y_prob_patient[:, i]
            )

            roc_auc = auc(fpr, tpr)

            # --------------------------------------------
            # Sensibilidad / especificidad
            # --------------------------------------------

            y_true_clase = (
                y_true_patient == clase
            ).astype(int)

            y_pred_clase = (
                y_pred_patient == clase
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_true_clase,
                y_pred_clase
            ).ravel()

            sensibilidad = (
                tp / (tp + fn)
                if (tp + fn) > 0 else 0
            )

            especificidad = (
                tn / (tn + fp)
                if (tn + fp) > 0 else 0
            )

            resultados.append({
                "Modelo": type(model).__name__,
                "Fold": fold,
                "Clase": clase,
                "AUC": roc_auc,
                "Sensibilidad": sensibilidad,
                "Especificidad": especificidad
            })

    return pd.DataFrame(resultados)

# =========================================================
# MODELOS
# =========================================================

rf_model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced"
)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

svm_model = SVC(
    probability=True,
    random_state=42,
    class_weight="balanced"
)

# =========================================================
# EVALUACIÓN
# =========================================================

df_rf = evaluar_modelo_cv_tabla(
    rf_model,
    X,
    y,
    groups,
    groups,
    escalar=False
)

df_lr = evaluar_modelo_cv_tabla(
    lr_model,
    X,
    y,
    groups,
    groups,
    escalar=True
)

df_svm = evaluar_modelo_cv_tabla(
    svm_model,
    X,
    y,
    groups,
    groups,
    escalar=True
)

# =========================================================
# RESULTADOS
# =========================================================

df_total = pd.concat([
    df_rf,
    df_lr,
    df_svm
])

print(df_total)

# =========================================================
# RESUMEN
# =========================================================

df_resumen = (
    df_total
    .groupby(["Modelo", "Clase"])
    .agg({
        "AUC": ["mean", "std"],
        "Sensibilidad": ["mean", "std"],
        "Especificidad": ["mean", "std"]
    })
    .reset_index()
)

print(df_resumen)
