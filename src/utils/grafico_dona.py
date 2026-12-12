import pandas as pd
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np

# =========================================================
# CARGAR DATASETS
# =========================================================

df_pose = pd.read_csv("data/features_dataset.csv")
index_df = pd.read_csv("data/dataset_index.csv")
clinical_df = pd.read_csv("data/dataset_clinico_preprocesado.csv")

label_map = {
    "Normal": "normal",
    "pobre repertorio motor": "pobre_repertorio",
    "Sincrónico rígido": "sincronico_rigido"
}

clinical_df["Movimiento general 1"] = (
    clinical_df["Movimiento general 1"]
    .map(label_map)
)

import pandas as pd
import matplotlib.pyplot as plt

def grafico_dona_clases(
    df,
    columna_clase,
    columna_paciente=None,
    titulo='Distribución de clases',
    guardar_como=None,
    figsize=(6, 6)
):
    """
    Genera un gráfico de dona con la distribución de clases y el total n al centro.

    Parámetros
    ----------
    df : pandas.DataFrame
        Dataset a analizar.
    columna_clase : str
        Nombre de la columna con las etiquetas de clase.
    columna_paciente : str o None
        Si se especifica, calcula la distribución por paciente único.
    titulo : str
        Título del gráfico.
    guardar_como : str o None
        Ruta para guardar la figura.
    figsize : tuple
        Tamaño de la figura.
    """

    # ------------------------------------------------------------------
    # Obtener una sola etiqueta por paciente (si corresponde)
    # ------------------------------------------------------------------
    if columna_paciente is not None:
        # Verificar consistencia de etiquetas por paciente
        inconsistentes = (
            df.groupby(columna_paciente)[columna_clase]
              .nunique()
              .loc[lambda x: x > 1]
        )

        if len(inconsistentes) > 0:
            print('⚠️ Pacientes con más de una etiqueta:')
            print(inconsistentes)

        # Tomar la primera etiqueta de cada paciente
        datos = (
            df.groupby(columna_paciente)[columna_clase]
              .first()
        )
    else:
        datos = df[columna_clase]

    # Contar clases
    conteos = datos.value_counts().sort_index()
    total = conteos.sum()

    # Colores suaves
    colores = ['#7EA6E0', '#8BCB9B', '#E6B37A', '#C7A6E6']

    def autopct_func(pct):
        n = int(round(pct * total / 100))
        return f'{pct:.1f}%\\n(n={n})'

    # ------------------------------------------------------------------
    # Crear figura
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    wedges, texts, autotexts = ax.pie(
        conteos,
        labels=conteos.index,
        colors=colores[:len(conteos)],
        startangle=90,
        counterclock=False,
        autopct=autopct_func,
        pctdistance=0.78,
        labeldistance=1.08,
        wedgeprops=dict(
            width=0.38,
            edgecolor='white',
            linewidth=2
        ),
        textprops=dict(fontsize=11)
    )

    # Estilo de porcentajes
    for t in autotexts:
        t.set_fontsize(10)
        t.set_fontweight('semibold')
        t.set_color('black')

    # Texto central
    ax.text(
        0, 0.06,
        f'n = {total}',
        ha='center',
        va='center',
        fontsize=18,
        fontweight='bold'
    )

    ax.text(
        0, -0.10,
        'pacientes' if columna_paciente else 'registros',
        ha='center',
        va='center',
        fontsize=11,
        color='dimgray'
    )

    # Título
    ax.set_title(
        titulo,
        fontsize=14,
        fontweight='semibold',
        pad=18
    )

    ax.axis('equal')

    # Guardar
    if guardar_como:
        plt.savefig(
            guardar_como,
            dpi=300,
            bbox_inches='tight',
            facecolor='white'
        )

    plt.show()

    # Tabla resumen
    resumen = pd.DataFrame({
        'Clase': conteos.index,
        'Frecuencia': conteos.values,
        'Porcentaje': (conteos.values / total * 100).round(2)
    })

    print(resumen.to_string(index=False))

    return resumen

grafico_dona_clases(
    df=df_pose,
    columna_clase='label',
    columna_paciente='patient_id',
    titulo='Distribución de clases en pacientes con registros de video',
    guardar_como='dist_clases_videos_pacientes.png'
)