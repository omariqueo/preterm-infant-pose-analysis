import pandas as pd


def cargar_outer_folds(path, patient_ids):

    folds_df = pd.read_csv(path)

    patient_ids = set(patient_ids)

    outer_folds = []

    for fold in sorted(folds_df["fold"].unique()):

        # Pacientes que originalmente pertenecen a este fold
        fold_patients = set(
            folds_df[
                folds_df["fold"] == fold
            ]["patient_id"]
        )

        # Mantener solamente los pacientes
        # presentes en el experimento actual
        test_patients = fold_patients.intersection(patient_ids)

        train_patients = patient_ids - test_patients

        outer_folds.append({
            "fold": fold,
            "train_patients": train_patients,
            "test_patients": test_patients
        })

    # Verificar que todos los pacientes del experimento
    # aparecen exactamente una vez como test
    todos_test = set()

    for fold in outer_folds:
        todos_test.update(fold["test_patients"])

    assert todos_test == patient_ids

    return outer_folds