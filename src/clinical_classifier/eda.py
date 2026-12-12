import pandas as pd
from sklearn.linear_model import LogisticRegression
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

# =========================================================
# CARGAR DATASET
# =========================================================

df = pd.read_csv("data/dataset_clinico_preprocesado.csv")

# seleccionar solo variables numéricas
df_num = df.select_dtypes(include=["number"])

# matriz de correlación de Pearson
corr_matrix = df_num.corr(method="pearson")

# mostrar la matriz completa
print(corr_matrix.round(2))

# quedarnos con el triángulo superior para no repetir pares
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

# convertir a lista de pares y filtrar
corr_pairs = (
    upper.stack()
         .reset_index()
)

corr_pairs.columns = ["var1", "var2", "r"]

corr_pairs = corr_pairs[abs(corr_pairs["r"]) > 0.7]

print(corr_pairs.sort_values(by="r", key=abs, ascending=False))

vars_interes = [
    "Peso de Nacimiento",
    "Edad gestacional de nacimiento",
    "días de hospitalización",
    "Días VMNI",
    "días de o2 terapia"
]

corr_small = df[vars_interes].corr()

plt.figure(figsize=(6, 5))
sns.heatmap(
    corr_small,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1, vmax=1
)

plt.title("Correlación entre variables clínicas seleccionadas")
plt.tight_layout()
plt.show()