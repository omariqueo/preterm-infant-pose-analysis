from pathlib import Path
import pandas as pd

def escapar_latex(texto):
    """
    Escapa caracteres especiales de LaTeX en nombres de variables.
    """
    reemplazos = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}"
    }

    texto = str(texto)

    for caracter, reemplazo in reemplazos.items():
        texto = texto.replace(caracter, reemplazo)

    return texto

# ==========================================================
# Configuración
# ==========================================================
BASE_DIR = Path("data/resultados")

experimentos = [
    "anormal_vs_normal",
    "sr_vs_pr"
]

algoritmos = [
    "lr",
    "svm"
]


# ==========================================================
# Procesamiento
# ==========================================================
for carpeta in BASE_DIR.iterdir():

    if not carpeta.is_dir():
        continue

    print(f"\nProcesando carpeta: {carpeta.name}")

    for experimento in experimentos:

        archivo_lr = carpeta / (
            f"ranking_variables_lr_{experimento}.csv"
        )

        archivo_svm = carpeta / (
            f"ranking_variables_svm_{experimento}.csv"
        )

        # Verificar que existan ambos archivos
        if not archivo_lr.exists() or not archivo_svm.exists():
            print(
                f"  Omitiendo {experimento}: "
                "faltan archivos LR o SVM"
            )
            continue

        print(f"  Experimento: {experimento}")

        # Leer CSV
        df_lr = pd.read_csv(archivo_lr)
        df_svm = pd.read_csv(archivo_svm)

        # Asumir estructura:
        # Variable | F-score
        df_lr.columns = ["Variable", "F-score"]
        df_svm.columns = ["Variable", "F-score"]

        # Renombrar F-score
        df_lr = df_lr.rename(
            columns={"F-score": "F-score LR"}
        )

        df_svm = df_svm.rename(
            columns={"F-score": "F-score SVM"}
        )

        # Unión de variables seleccionadas
        df = pd.merge(
            df_lr,
            df_svm,
            on="Variable",
            how="outer"
        )

        # F-score ANOVA común
        df["F-score"] = (
            df["F-score LR"]
            .combine_first(df["F-score SVM"])
        )

        # Marcar selección del modelo
        df["LR"] = df["F-score LR"].notna().map({
            True: r"\checkmark",
            False: ""
        })

        df["SVM"] = df["F-score SVM"].notna().map({
            True: r"\checkmark",
            False: ""
        })

        # Ordenar por F-score descendente
        df = df.sort_values(
            by="F-score",
            ascending=False
        )

        # Redondear
        df["F-score"] = df["F-score"].round(4)

        # Tabla final
        df = df[
            [
                "Variable",
                "F-score",
                "LR",
                "SVM"
            ]
        ]

        # Escapar nombres de variables para LaTeX
        df["Variable"] = df["Variable"].apply(escapar_latex)

        # Generar LaTeX
        latex = df.to_latex(
            index=False,
            escape=False,
            longtable=True,
            column_format="lrrc",
            caption=(
                f"Variables seleccionadas mediante ANOVA "
                f"para el experimento "
                f"{experimento.replace('_', ' ')} "
                f"en {carpeta.name}."
            ),
            label=f"tab:{carpeta.name}_{experimento}"
        )

        # Guardar tabla
        salida = carpeta / (
            f"{experimento}_lr_svm.tex"
        )

        with open(salida, "w", encoding="utf-8") as f:
            f.write(latex)

        print(f"    -> Generado: {salida}")

print("\nProceso terminado.")