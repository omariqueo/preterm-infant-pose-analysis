import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_curve, auc, confusion_matrix, roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.base import clone
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

import pandas as pd
import numpy as np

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


def generar_selector_grid(
    X,
    codificar_categoricas=False
):

    if codificar_categoricas:

        categoricas = X.select_dtypes(
            include=["object", "category"]
        ).columns

        numericas = X.select_dtypes(
            exclude=["object", "category"]
        ).columns

        encoder = OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False
        )

        encoder.fit(X[categoricas])

        n_features = (
            len(numericas)
            + len(encoder.get_feature_names_out())
        )

    else:

        n_features = X.shape[1]

    selector_grid = sorted(set(
        k for k in [
            5,
            10,
            20,
            30,
            40,
            50,
            75,
            n_features
        ]
        if k <= n_features
    ))

    return selector_grid


def preprocesar_datos(
    X_train,
    X_test=None,
    escalar=True,
    codificar_categoricas=False
):
    """
    Preprocesa los datos de entrenamiento (y opcionalmente los de prueba).

    Pasos:
        1. One-Hot Encoding (opcional)
        2. Escalado (opcional)

    Returns
    -------
    X_train_proc
    X_test_proc
    encoder
    scaler
    feature_names
    """

    encoder = None
    scaler = None

    # ==========================================
    # Detectamos los tipos de las columnas
    # ==========================================
    categoricas = X_train.select_dtypes(
        include=["object", "category"]
    ).columns

    numericas = X_train.select_dtypes(
        exclude=["object", "category"]
    ).columns

    X_train_num = X_train[numericas]
    X_train_cat = X_train[categoricas]

    # ==========================================
    # ONE-HOT ENCODING
    # ==========================================

    if codificar_categoricas:

        encoder = OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=False
        )

        # Codificamos únicamente las categóricas
        X_train_cat = encoder.fit_transform(X_train_cat)
        cat_names = encoder.get_feature_names_out(categoricas)

        X_train_proc = np.hstack([
            X_train_num.to_numpy(),
            X_train_cat
        ])

        feature_names = np.concatenate([
            numericas.to_numpy(),
            cat_names
        ])

        if X_test is not None:

            X_test_num = X_test[numericas]

            X_test_cat = X_test[categoricas]

            X_test_cat = encoder.transform(X_test_cat)

            X_test_proc = np.hstack([
                X_test_num.to_numpy(),
                X_test_cat
            ])

        else:

            X_test_proc = None

    else:

        X_train_proc = X_train.values

        feature_names = X_train.columns.to_numpy()

        if X_test is not None:

            X_test_proc = X_test.values

        else:

            X_test_proc = None

    # ==========================================
    # ESCALADO
    # ==========================================

    if escalar:

        scaler = StandardScaler()

        X_train_proc = scaler.fit_transform(
            X_train_proc
        )

        if X_test_proc is not None:

            X_test_proc = scaler.transform(
                X_test_proc
            )

    return (
        X_train_proc,
        X_test_proc,
        encoder,
        scaler,
        feature_names
    )


def filtrar_clases(
    df,
    clases,
    label="label",
    patient_id="patient_id",
    columnas_eliminar=None,
):
    """
    Filtra las clases y separa X, y y groups.

    Parameters
    ----------
    columnas_eliminar : list[str] | None
        Columnas que no deben utilizarse como variables predictoras.
    """

    df_temp = df[df[label].isin(clases)].copy()

    if columnas_eliminar is None:
        X = df_temp[feature_cols]
    else:
        X = df_temp.drop(columns=columnas_eliminar)

    y = df_temp[label]
    groups = df_temp[patient_id]

    return X, y, groups


def evaluar_fold(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    patient_test,
    feature_cols,
    classes,
    fold,
    escalar=False,
    clase_positiva=None,
    calcular_importancias=True,
    selector=None,
    devolver_probabilidades=False,
    threshold=None,
    codificar_categoricas=False
):
    print(f"\nFold {fold} - {type(model).__name__}")

    resultados_fold = []
    importancias_fold = []

    clf = clone(model)

    (
        X_train_scaled,
        X_test_scaled,
        encoder,
        scaler,
        feature_names
    ) = preprocesar_datos(
        X_train,
        X_test,
        escalar=escalar,
        codificar_categoricas=codificar_categoricas
    )

    # Cuando quiera hacer Selección de Variables, debo aplicar el selector a cada fold, para evitar data leakage.
    if selector is not None:

        selector_fold = clone(selector)

        selector_fold.fit(
            X_train_scaled,
            y_train
        )

        X_train_scaled = selector_fold.transform(
            X_train_scaled
        )

        X_test_scaled = selector_fold.transform(
            X_test_scaled
        )

    # -------------------------------------------------
    # TRAIN
    # -------------------------------------------------
    clf.fit(X_train_scaled, y_train)

    if calcular_importancias:

        # =================================================
        # FEATURE IMPORTANCE INTERNA
        # =================================================

        # -------------------------------------------------
        # RANDOM FOREST
        # -------------------------------------------------

        if isinstance(clf, RandomForestClassifier):

            internal_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": clf.feature_importances_,
                "tipo": "internal",
                "fold": fold,
                "modelo": type(model).__name__
            })

            importancias_fold.append(internal_df)

            # =============================================
            # PERMUTATION IMPORTANCE
            # SOLO PARA RF
            # =============================================

            print("Calculando permutation importance...")

            perm = permutation_importance(
                clf,
                X_test_scaled,
                y_test,
                n_repeats=5,  # más rápido
                random_state=42,
                scoring="roc_auc_ovr"
            )

            perm_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": perm.importances_mean,
                "tipo": "permutation",
                "fold": fold,
                "modelo": type(model).__name__
            })

            importancias_fold.append(perm_df)

        # -------------------------------------------------
        # LOGISTIC REGRESSION
        # -------------------------------------------------

        elif isinstance(clf, LogisticRegression):

            # =============================================
            # IMPORTANCIA INTERNA (coeficientes)
            # =============================================

            coef_abs = np.mean(
                np.abs(clf.coef_),
                axis=0
            )

            internal_df = pd.DataFrame({
                "feature": feature_cols,
                "importance": coef_abs,
                "tipo": "internal",
                "fold": fold,
                "modelo": type(model).__name__
            })

            importancias_fold.append(internal_df)

            # =============================================
            # PERMUTATION IMPORTANCE
            # =============================================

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
                "feature": feature_cols,
                "importance": perm.importances_mean,
                "tipo": "permutation",
                "fold": fold,
                "modelo": type(model).__name__
            })

            importancias_fold.append(perm_df)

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

        # ==========================================
        # Predicción final
        # ==========================================

        if len(classes) == 2 and threshold is not None:

            idx_pos = list(classes).index(clase_positiva)
            prob_pos = mean_probs[idx_pos]

            if prob_pos >= threshold:
                row["y_pred"] = clase_positiva
            else:
                row["y_pred"] = [
                    c for c in classes
                    if c != clase_positiva
                ][0]

        else:

            row["y_pred"] = classes[np.argmax(mean_probs)]

        patient_rows.append(row)

    patient_df = pd.DataFrame(patient_rows)

    es_binario = len(classes) == 2

    # =================================================
    # MÉTRICAS
    # =================================================

    y_true_patient = patient_df["y_true"]
    y_pred_patient = patient_df["y_pred"]

    y_prob_patient = patient_df[
        [f"prob_{c}" for c in classes]
    ].values

    # =================================================
    # CASO BINARIO
    # =================================================

    if es_binario:

        if clase_positiva is None:
            clase_positiva = classes[1]

        y_true_bin = (
            y_true_patient == clase_positiva
        ).astype(int)

        idx_clase_positiva = list(classes).index(clase_positiva)

        roc_auc = roc_auc_score(
            y_true_bin,
            y_prob_patient[:, idx_clase_positiva]
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true_bin,
            (y_pred_patient == clase_positiva).astype(int)
        ).ravel()

        sensibilidad = (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0
        )

        especificidad = (
            tn / (tn + fp)
            if (tn + fp) > 0 else 0
        )

        resultados_fold.append({
            "Modelo": type(model).__name__,
            "Fold": fold,
            "Clase": clase_positiva,
            "AUC": roc_auc,
            "Sensibilidad": sensibilidad,
            "Especificidad": especificidad
        })

    # =================================================
    # CASO MULTICLASE
    # =================================================

    else:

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

            resultados_fold.append({
                "Modelo": type(model).__name__,
                "Fold": fold,
                "Clase": clase,
                "AUC": roc_auc,
                "Sensibilidad": sensibilidad,
                "Especificidad": especificidad
            })

    if devolver_probabilidades:

        probabilidades_df = patient_df.copy()
        probabilidades_df["Fold"] = fold

        return (
            resultados_fold,
            importancias_fold,
            probabilidades_df
        )

    return (
        resultados_fold,
        importancias_fold
    )


def evaluar_modelo_cv(
    model,
    X,
    y,
    groups,
    feature_cols,
    escalar=False,
    n_splits=5,
    clase_positiva=None,
    calcular_importancias=True,
    selector=None,
    devolver_probabilidades=False,
    codificar_categoricas=False,
    usar_groups=True,
):

    classes = np.unique(y)

    resultados = []
    importancias = []
    probabilidades = []

    # =====================================================
    # CROSS VALIDATION
    # =====================================================
    if usar_groups:

        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        split_iterator = cv.split(X, y, groups)

    else:

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        split_iterator = cv.split(X, y)

    for fold, (train_idx, test_idx) in enumerate(
        split_iterator,
        1
    ):
        # -------------------------------------------------
        # SPLIT
        # -------------------------------------------------

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        patient_test = groups.iloc[test_idx]

        if devolver_probabilidades:
            (
                resultados_fold,
                importancias_fold,
                probabilidades_fold
            ) = evaluar_fold(
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                patient_test=patient_test,
                feature_cols=feature_cols,
                classes=classes,
                fold=fold,
                escalar=escalar,
                clase_positiva=clase_positiva,
                calcular_importancias=calcular_importancias,
                selector=selector,
                devolver_probabilidades=True,
                codificar_categoricas=codificar_categoricas
            )

            probabilidades.append(probabilidades_fold)

        else:

            resultados_fold, importancias_fold = evaluar_fold(
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                patient_test=patient_test,
                feature_cols=feature_cols,
                classes=classes,
                fold=fold,
                escalar=escalar,
                clase_positiva=clase_positiva,
                calcular_importancias=calcular_importancias,
                selector=selector,
                codificar_categoricas=codificar_categoricas
            )

        resultados.extend(resultados_fold)
        importancias.extend(importancias_fold)

    # =====================================================
    # DATAFRAMES FINALES
    # =====================================================

    resultados_df = pd.DataFrame(resultados)

    if len(importancias) > 0:
        importancias_df = pd.concat(importancias)
    else:
        importancias_df = pd.DataFrame()

    if devolver_probabilidades:
        probabilidades_df = pd.concat(
            probabilidades,
            ignore_index=True
        )

    # Return que depende de devolver_probabilidades
    if devolver_probabilidades:

        return (
            resultados_df,
            importancias_df,
            probabilidades_df
        )

    return (
        resultados_df,
        importancias_df
    )


def generar_reporte_experimento(
    resultados,
    importancias,
    nombre_experimento,
    generar_csv_importancias=True
):
    """
    Genera:
    - resumen de métricas
    - resumen de importancias
    - CSVs de importancias

    Parámetros
    ----------
    resultados : list[pd.DataFrame]
        Lista con df_rf, df_lr, df_svm, etc.

    importancias : list[pd.DataFrame]
        Lista con imp_rf, imp_lr, imp_svm, etc.

    nombre_experimento : str
        Ej:
        'multiclase'
        'normal_vs_sr'
        'normal_vs_pr'
    """

    # =====================================================
    # RESULTADOS MÉTRICAS
    # =====================================================

    df_total = pd.concat(resultados)

    print("\nRESULTADOS CV")
    print(df_total)

    # =====================================================
    # RESUMEN MÉTRICAS
    # =====================================================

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

    print("\nRESUMEN MÉTRICAS")
    print(df_resumen)

    # =====================================================
    # IMPORTANCIAS
    # =====================================================

    if generar_csv_importancias:

        imp_total = pd.concat(
            [df for df in importancias if not df.empty]
        )

        imp_resumen = (
            imp_total
            .groupby([
                "modelo",
                "tipo",
                "feature"
            ])["importance"]
            .agg(["mean", "std"])
            .reset_index()
        )

        # =====================================================
        # MOSTRAR TOP FEATURES
        # =====================================================

        modelos = imp_resumen["modelo"].unique()
        tipos = imp_resumen["tipo"].unique()

        for modelo in modelos:

            for tipo in tipos:

                df_temp = (
                    imp_resumen[
                        (imp_resumen["modelo"] == modelo)
                        &
                        (imp_resumen["tipo"] == tipo)
                    ]
                    .sort_values(
                        "mean",
                        ascending=False
                    )
                )

                if df_temp.empty:
                    continue

                print("\n=================================================")
                print(f"{modelo} - {tipo}")
                print("=================================================")

                print(
                    df_temp[
                        ["feature", "mean", "std"]
                    ].head(15)
                )

                # =============================================
                # GUARDAR CSV
                # =============================================

                nombre_modelo = (
                    modelo
                    .replace("Classifier", "")
                    .replace(" ", "_")
                )

                archivo = (
                    f"{nombre_experimento}_"
                    f"{nombre_modelo}_"
                    f"{tipo}_importance.csv"
                )

                df_temp.to_csv(
                    archivo,
                    index=False
                )

        print("\nCSVs guardados correctamente.")
        return df_total, df_resumen, imp_resumen
    
    else:
        return df_total, df_resumen, None


def buscar_mejores_hiperparametros(
    constructor_modelo,
    param_grid,
    X,
    y,
    groups,
    feature_cols,
    metrica_objetivo="AUC",
    escalar=True,
    clase_positiva=None,
    n_splits=5,
    codificar_categoricas=False,
    selector_grid=None,
    usar_groups=True,
):
    """
    Realiza un Grid Search manual utilizando evaluar_modelo_cv().

    Parameters
    ----------
    constructor_modelo : función

        Ejemplo:

        lambda C, gamma: SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            probability=True,
            class_weight="balanced",
            random_state=42
        )

    param_grid : iterable de diccionarios

        Ejemplo:

        [
            {"C":1, "gamma":0.1},
            {"C":10, "gamma":"scale"},
            ...
        ]

    selector_grid : iterable

        Ejemplo:

        [5,10,15,20]

    metrica_objetivo :

        "AUC"
        "Sensibilidad"
        "Especificidad"
    """

    if selector_grid is None:

        selector_grid = generar_selector_grid(
            X,
            codificar_categoricas=codificar_categoricas
        )

    resultados_busqueda = []

    mejor_score = -float("inf")

    mejor_modelo = None
    mejor_selector = None
    mejores_parametros = None

    mejor_score = -float("inf")
    mejor_sensibilidad = -float("inf")
    mejor_especificidad = -float("inf")

    for k in selector_grid:

        selector = SelectKBest(
            score_func=f_classif,
            k=k
        )

        for params in param_grid:

            model = constructor_modelo(**params)

            resultados_df, _ = evaluar_modelo_cv(
                model=model,
                X=X,
                y=y,
                groups=groups,
                feature_cols=feature_cols,
                escalar=escalar,
                selector=selector,
                clase_positiva=clase_positiva,
                calcular_importancias=False,
                n_splits=n_splits,
                codificar_categoricas=codificar_categoricas,
                usar_groups=usar_groups
            )

            score = resultados_df[metrica_objetivo].mean()
            sensibilidad = resultados_df["Sensibilidad"].mean()
            especificidad = resultados_df["Especificidad"].mean()

            fila = {
                "k": k,
                **params,
                "score": score,
                "sensibilidad": sensibilidad,
                "especificidad": especificidad
            }

            resultados_busqueda.append(fila)

            # Contiene un criterio de desempate si es que el AUC es el mismo, se prioriza la sensibilidad y luego la especificidad.
            if (
                score > mejor_score
                or
                (
                    score == mejor_score
                    and sensibilidad > mejor_sensibilidad
                )
                or
                (
                    score == mejor_score
                    and sensibilidad == mejor_sensibilidad
                    and especificidad > mejor_especificidad
                )
            ):

                mejor_score = score
                mejor_sensibilidad = sensibilidad
                mejor_especificidad = especificidad

                mejor_modelo = clone(model)
                mejor_selector = clone(selector)

                mejores_parametros = {
                    "k": k,
                    **params
                }

    resultados_busqueda = pd.DataFrame(
        resultados_busqueda
    )

    return (
        mejor_modelo,
        mejor_selector,
        mejores_parametros,
        mejor_score,
        resultados_busqueda,
    )


def evaluar_modelo_nested_cv(
    constructor_modelo,
    param_grid,
    X,
    y,
    groups,
    feature_cols,
    metrica_objetivo="AUC",
    escalar=True,
    clase_positiva=None,
    n_splits_outer=5,
    n_splits_inner=5,
    usar_mejor_umbral=False,
    codificar_categoricas=False,
    selector_grid=None,
    usar_groups=True,
    outer_folds=None
):
    if selector_grid is None:

        selector_grid = generar_selector_grid(
            X,
            codificar_categoricas=codificar_categoricas
        )

    # --------------------------------
    # Paso 1: Inicializar listas para almacenar resultados.
    # --------------------------------

    resultados_outer = []

    # --------------------------------
    # Paso 2: Separar los datos en folds para el Outer CV.
    # --------------------------------

    if outer_folds is None:

        # --------------------------------
        # Comportamiento original
        # --------------------------------

        if usar_groups:

            outer_cv = StratifiedGroupKFold(
                n_splits=n_splits_outer,
                shuffle=True,
                random_state=42
            )

            outer_split = [
                (fold, train_idx, test_idx)
                for fold, (train_idx, test_idx)
                in enumerate(
                    outer_cv.split(X, y, groups),
                    1
                )
            ]

        else:

            outer_cv = StratifiedKFold(
                n_splits=n_splits_outer,
                shuffle=True,
                random_state=42
            )

            outer_split = [
                (fold, train_idx, test_idx)
                for fold, (train_idx, test_idx)
                in enumerate(
                    outer_cv.split(X, y),
                    1
                )
            ]

    else:

        # --------------------------------
        # Usar folds comunes predefinidos
        # --------------------------------

        outer_split = []

        for fold_info in outer_folds:

            fold = fold_info["fold"]

            train_patients = fold_info["train_patients"]
            test_patients = fold_info["test_patients"]

            train_idx = np.where(
                groups.isin(train_patients)
            )[0]

            test_idx = np.where(
                groups.isin(test_patients)
            )[0]

            outer_split.append(
                (fold, train_idx, test_idx)
            )

    # --------------------------------
    # Paso 3: Bucle sobre los folds del Outer CV.
    # --------------------------------

    for fold, train_idx, test_idx in outer_split:
        # --------------------------------
        # Paso 4: Dividir los datos en entrenamiento y prueba para el fold actual.
        # --------------------------------

        X_train_outer = X.iloc[train_idx]
        X_test_outer = X.iloc[test_idx]

        y_train_outer = y.iloc[train_idx]
        y_test_outer = y.iloc[test_idx]

        groups_train_outer = groups.iloc[train_idx]
        groups_test_outer = groups.iloc[test_idx]

        # --------------------------------
        # Paso 5: Buscar los mejores hiperparámetros usando el Inner CV.
        # --------------------------------

        (
            _, 
            mejor_selector,
            mejores_parametros,
            mejor_score,
            _
        ) = buscar_mejores_hiperparametros(
            constructor_modelo=constructor_modelo,
            param_grid=param_grid,
            selector_grid=selector_grid,
            X=X_train_outer,
            y=y_train_outer,
            groups=groups_train_outer,
            feature_cols=feature_cols,
            metrica_objetivo=metrica_objetivo,
            escalar=escalar,
            clase_positiva=clase_positiva,
            n_splits=n_splits_inner,
            codificar_categoricas=codificar_categoricas,
            usar_groups=usar_groups
        )

        # --------------------------------
        # Paso 6: Construir nuevamente el modelo.
        # --------------------------------

        params_modelo = mejores_parametros.copy()
        k = params_modelo.pop("k")
        modelo = constructor_modelo(**params_modelo)

        # --------------------------------
        # Paso 7: Construir nuevamente el selector.
        # --------------------------------

        selector = SelectKBest(
            score_func=f_classif,
            k=k
        )

        # --------------------------------
        # Paso NUEVO: Evaluar el modelo en el fold del Inner CV para obtener probabilidade y hacer ajuste de umbral.
        # --------------------------------
        mejor_umbral = None

        if usar_mejor_umbral:
            _, _, probabilidades_df = evaluar_modelo_cv(
                model=modelo,
                X=X_train_outer,
                y=y_train_outer,
                groups=groups_train_outer,
                feature_cols=feature_cols,
                escalar=escalar,
                clase_positiva=clase_positiva,
                calcular_importancias=False,
                selector=selector,
                n_splits=n_splits_inner,
                devolver_probabilidades=True,
                codificar_categoricas=codificar_categoricas,
                usar_groups=usar_groups
            )

            mejor_umbral, _ = buscar_mejor_umbral(
                probabilidades_df=probabilidades_df,
                clase_positiva=clase_positiva,
                especificidad_minima=0.6
            )

        # --------------------------------
        # Paso 8: Evaluar el modelo en el fold del Outer CV.
        # --------------------------------

        resultados_fold, _ = evaluar_fold(
            model=modelo,
            X_train=X_train_outer,
            X_test=X_test_outer,
            y_train=y_train_outer,
            y_test=y_test_outer,
            patient_test=groups_test_outer,
            feature_cols=feature_cols,
            classes=np.unique(y),
            fold=fold,
            escalar=escalar,
            clase_positiva=clase_positiva,
            calcular_importancias=False,
            selector=selector,
            threshold=mejor_umbral,
            codificar_categoricas=codificar_categoricas
        )

        # --------------------------------
        # Paso 9: Combinar métricas e hiperparámetros.
        # --------------------------------

        for resultado in resultados_fold:

            resultado.update(mejores_parametros)

            resultado["Score_inner"] = mejor_score
            
            if usar_mejor_umbral:
                resultado["Threshold"] = mejor_umbral

            resultados_outer.append(resultado)
    
    # --------------------------------
    # Paso 10: Convertir a DataFrame.
    # --------------------------------

    resultados_outer = pd.DataFrame(resultados_outer)

    return resultados_outer


def buscar_mejor_umbral(
    probabilidades_df,
    clase_positiva,
    especificidad_minima=0.6,
):
    """
    Busca el umbral que maximiza la sensibilidad sujeto a una
    especificidad mínima.

    Parameters
    ----------
    probabilidades_df : pd.DataFrame
        DataFrame devuelto por evaluar_modelo_cv con las probabilidades
        por paciente.

    clase_positiva : str
        Nombre de la clase positiva.

    especificidad_minima : float
        Restricción mínima de especificidad.

    n_thresholds : int
        Número de umbrales entre 0 y 1.

    Returns
    -------
    mejor_umbral : float

    resultados_df : pd.DataFrame
        Sensibilidad y especificidad para cada umbral.
    """

    y_true = (
        probabilidades_df["y_true"] == clase_positiva
    ).astype(int)

    y_prob = probabilidades_df[f"prob_{clase_positiva}"]

    resultados = []

    thresholds = np.sort(probabilidades_df[f"prob_{clase_positiva}"].unique())
    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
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
            "Threshold": threshold,
            "Sensibilidad": sensibilidad,
            "Especificidad": especificidad
        })

    resultados_df = pd.DataFrame(resultados)

    # Cumplen la restricción
    candidatos = resultados_df[
        resultados_df["Especificidad"] >= especificidad_minima
    ]

    if candidatos.empty:

        raise ValueError(
            "No existe un umbral que cumpla la especificidad mínima."
        )

    # Desempate:
    # 1. Mayor sensibilidad
    # 2. Mayor especificidad
    # 3. Umbral más cercano a 0.5

    mejor = (
        candidatos
        .sort_values(
            by=[
                "Sensibilidad",
                "Especificidad",
                "Threshold"
            ],
            ascending=[
                False,
                False,
                True
            ]
        )
        .iloc[0]
    )

    return (
        mejor["Threshold"],
        resultados_df
    )


def entrenar_modelo_final(
    constructor_modelo,
    mejores_parametros,
    X,
    y,
    escalar=True,
    codificar_categoricas=False
):
    """
    Entrena el modelo definitivo utilizando todo el conjunto de datos.

    Returns
    -------
    modelo
        Modelo entrenado.

    selector
        Selector entrenado.

    scaler
        Scaler entrenado (o None).

    variables_seleccionadas
        Lista de variables seleccionadas.

    ranking_variables
        DataFrame con el ranking ANOVA.
    """

    # --------------------------------
    # Reconstruir modelo
    # --------------------------------

    params_modelo = mejores_parametros.copy()

    k = params_modelo.pop("k")

    modelo = constructor_modelo(**params_modelo)

    (
        X_proc,
        _,
        encoder,
        scaler,
        feature_names
    ) = preprocesar_datos(
        X,
        escalar=escalar,
        codificar_categoricas=codificar_categoricas
    )

    # --------------------------------
    # Selector
    # --------------------------------

    selector = SelectKBest(
        score_func=f_classif,
        k=k
    )

    selector.fit(
        X_proc,
        y
    )

    X_selected = selector.transform(X_proc)

    # --------------------------------
    # Entrenar modelo final
    # --------------------------------

    modelo.fit(
        X_selected,
        y
    )

    # --------------------------------
    # Variables seleccionadas
    # --------------------------------

    variables_seleccionadas = list(
        feature_names[selector.get_support()]
    )

    # --------------------------------
    # Ranking de variables
    # --------------------------------

    ranking_variables = pd.DataFrame({
        "Variable": feature_names,
        "F_score": selector.scores_,
        "Seleccionada": selector.get_support()
    })

    ranking_variables = ranking_variables.sort_values(
        by="F_score",
        ascending=False
    ).reset_index(drop=True)

    ranking_variables_seleccionadas = (
        ranking_variables
        .query("Seleccionada")
        .drop(columns="Seleccionada")
        .reset_index(drop=True)
    )

    return (
        modelo,
        selector,
        scaler,
        variables_seleccionadas,
        ranking_variables,
        ranking_variables_seleccionadas
    )