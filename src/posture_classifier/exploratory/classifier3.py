# Clasificador que incorpora la obtención de importancias internas y por permutación, además de evaluar métricas por paciente.
# Ver. 3: Se añade SelectKBest

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.base import clone

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.feature_selection import (
    SelectKBest,
    f_classif
)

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
# FEATURES
# =========================================================

feature_cols = [

    # ROTACIÓN
    "max_rotation",
    "std_rotation",

    # SINCRONÍA
    "leg_sync_corr",
    "leg_sync_diff",
    "leg_sync_angle",

    "arm_sync_corr",
    "arm_sync_diff",
    "arm_sync_angle",

    # JERK
    "jerk_arms",
    "jerk_legs",

    # GLOBALES
    "movement_energy",
    "body_activation",
    "complexity",
    "global_synchrony",
    "high_freq_energy",

    # RODILLAS
    "corr_lr",
    "vel_corr",

    "energy_L",
    "energy_R",
    "global_energy",

    "dominance_ratio",
    "mean_difference",
    "std_difference",

    "mean_lift",
    "max_lift",

    "suspended_ratio",
    "longest_suspension",

    "rigid_sync_ratio",
    "rigid_sync_persistence",

    "entropy",

    "movement_range",

    #"rigid_sync_score"
    "mean_active_limbs",
    "inactive_ratio",

    "knee_angle_symmetry"
]

X = df[feature_cols]
y = df["label"]

# IMPORTANTÍSIMO:
# groups = pacientes
groups = df["patient_id"]

# =========================================================
# FUNCIÓN PRINCIPAL
# =========================================================

def evaluar_modelo_cv(
    model,
    X,
    y,
    groups,
    feature_cols,
    escalar=False,
    n_splits=5,
    k_features=None,
    calcular_importancias=False
):

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    classes = np.unique(y)

    resultados = []
    importancias = []

    # =====================================================
    # CROSS VALIDATION
    # =====================================================

    for fold, (train_idx, test_idx) in enumerate(
        sgkf.split(X, y, groups),
        1
    ):

        print(f"\nFold {fold} - {type(model).__name__}")

        # -------------------------------------------------
        # SPLIT
        # -------------------------------------------------

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        patient_test = groups.iloc[test_idx]

        clf = clone(model)

        # -------------------------------------------------
        # ESCALADO
        # -------------------------------------------------

        if escalar:

            scaler = StandardScaler()

            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

        else:

            X_train_scaled = X_train.values
            X_test_scaled = X_test.values

        # -------------------------------------------------
        # SELECT KBEST
        # -------------------------------------------------

        if k_features is not None:

            selector = SelectKBest(
                score_func=f_classif,
                k=k_features
            )

            X_train_scaled = selector.fit_transform(
                X_train_scaled,
                y_train
            )

            X_test_scaled = selector.transform(
                X_test_scaled
            )

            selected_cols = np.array(
                feature_cols
            )[selector.get_support()]

        else:

            selected_cols = np.array(feature_cols)

        # -------------------------------------------------
        # TRAIN
        # -------------------------------------------------

        clf.fit(X_train_scaled, y_train)

        # =================================================
        # FEATURE IMPORTANCE
        # =================================================

        if calcular_importancias:

            # -------------------------------------------------
            # RANDOM FOREST
            # -------------------------------------------------

            if isinstance(clf, RandomForestClassifier):

                internal_df = pd.DataFrame({
                    "feature": selected_cols,
                    "importance": clf.feature_importances_,
                    "tipo": "internal",
                    "fold": fold,
                    "modelo": type(model).__name__
                })

                importancias.append(internal_df)

                print("Calculando permutation importance...")

                perm = permutation_importance(
                    clf,
                    X_test_scaled,
                    y_test,
                    n_repeats=5,
                    random_state=42,
                    scoring="roc_auc_ovr"
                )

                perm_df = pd.DataFrame({
                    "feature": selected_cols,
                    "importance": perm.importances_mean,
                    "tipo": "permutation",
                    "fold": fold,
                    "modelo": type(model).__name__
                })

                importancias.append(perm_df)

            # -------------------------------------------------
            # LOGISTIC REGRESSION
            # -------------------------------------------------

            elif isinstance(clf, LogisticRegression):

                coef_abs = np.mean(
                    np.abs(clf.coef_),
                    axis=0
                )

                internal_df = pd.DataFrame({
                    "feature": selected_cols,
                    "importance": coef_abs,
                    "tipo": "internal",
                    "fold": fold,
                    "modelo": type(model).__name__
                })

                importancias.append(internal_df)

                print("Calculando permutation importance LR...")

                perm = permutation_importance(
                    clf,
                    X_test_scaled,
                    y_test,
                    n_repeats=5,
                    random_state=42,
                    scoring="roc_auc_ovr"
                )

                perm_df = pd.DataFrame({
                    "feature": selected_cols,
                    "importance": perm.importances_mean,
                    "tipo": "permutation",
                    "fold": fold,
                    "modelo": type(model).__name__
                })

                importancias.append(perm_df)

            # -------------------------------------------------
            # SVM
            # -------------------------------------------------

            elif isinstance(clf, SVC):

                # SVM sin importance
                pass

        # =================================================
        # PREDICCIONES POR VIDEO
        # =================================================

        y_pred_video = clf.predict(X_test_scaled)
        y_prob_video = clf.predict_proba(X_test_scaled)

        # =================================================
        # DATAFRAME TEMPORAL
        # =================================================

        temp_df = pd.DataFrame({
            "patient_id": patient_test.values,
            "y_true": y_test.values,
            "y_pred": y_pred_video
        })

        for i, clase in enumerate(classes):

            temp_df[f"prob_{clase}"] = y_prob_video[:, i]

        # =================================================
        # AGREGAR POR PACIENTE
        # =================================================

        patient_rows = []

        for patient_id, group_df in temp_df.groupby("patient_id"):

            row = {}

            row["patient_id"] = patient_id

            # etiqueta real
            row["y_true"] = group_df["y_true"].mode()[0]

            # promedio probabilidades
            mean_probs = []

            for clase in classes:

                mean_prob = group_df[f"prob_{clase}"].mean()

                row[f"prob_{clase}"] = mean_prob

                mean_probs.append(mean_prob)

            # predicción final
            row["y_pred"] = classes[np.argmax(mean_probs)]

            patient_rows.append(row)

        patient_df = pd.DataFrame(patient_rows)

        # =================================================
        # MÉTRICAS
        # =================================================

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

            # ---------------------------------------------
            # AUC
            # ---------------------------------------------

            fpr, tpr, _ = roc_curve(
                y_true_bin[:, i],
                y_prob_patient[:, i]
            )

            roc_auc = auc(fpr, tpr)

            # ---------------------------------------------
            # Sensibilidad / especificidad
            # ---------------------------------------------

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

    # =====================================================
    # DATAFRAMES FINALES
    # =====================================================

    resultados_df = pd.DataFrame(resultados)

    if len(importancias) > 0:
        importancias_df = pd.concat(importancias)
    else:
        importancias_df = pd.DataFrame()

    return resultados_df, importancias_df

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
# MODELO A EVALUAR
# =========================================================

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight="balanced"
)

# =========================================================
# BÚSQUEDA DEL MEJOR K
# =========================================================

resultados_k = []

for k in range(5, len(feature_cols) + 1):

    print(f"\nEvaluando K = {k}")

    df_lr, _ = evaluar_modelo_cv(
        lr_model,
        X,
        y,
        groups,
        feature_cols,
        escalar=True,
        k_features=k,
        calcular_importancias=False
    )

    resumen_auc = (
        df_lr
        .groupby("Clase")["AUC"]
        .mean()
    )

    resultados_k.append({
        "K": k,
        "AUC_Normal": resumen_auc["normal"],
        "AUC_PR": resumen_auc["pobre_repertorio"],
        "AUC_CS": resumen_auc["sincronico_rigido"],
        "AUC_Mean": resumen_auc.mean()
    })

df_k = pd.DataFrame(resultados_k)

print("\nRESULTADOS K")
print(
    df_k.sort_values(
        "AUC_Mean",
        ascending=False
    )
)

df_k.to_csv(
    "selectkbest_results.csv",
    index=False
)