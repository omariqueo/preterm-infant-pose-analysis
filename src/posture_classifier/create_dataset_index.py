"""
Script: create_dataset_index.py

Descripción
-----------
Este script construye un índice del dataset de videos de General Movements (GMs).
El índice se genera recorriendo la carpeta `data/videos_GMs`, donde los videos
están organizados en subcarpetas según el tipo de movimiento. Cada subcarpeta
corresponde a una etiqueta de clase.

El script crea un archivo `dataset_index.csv` que contiene metadatos de cada video
y que será utilizado posteriormente en el pipeline de procesamiento y clasificación.

Estructura esperada del dataset
-------------------------------
data/
    videos_GMs/
        movimiento_A/
            101.mov
            101.1.mov
        movimiento_B/
            102.mov

Convención de nombres de archivos
---------------------------------
Los videos siguen el formato:

    id_paciente.mov
    id_paciente.n.mov

donde:
- `id_paciente` corresponde al identificador del paciente
- `.n` indica videos adicionales del mismo paciente

Ejemplos:
    101.mov
    101.1.mov
    101.2.mov

El script extrae automáticamente el `patient_id` a partir del nombre del archivo.

Salida
-----
Se genera el archivo:

    data/dataset_index.csv

con las columnas:

- video_id: identificador único del video
- patient_id: identificador del paciente
- label: tipo de movimiento (nombre de la carpeta)
- file_name: nombre original del archivo de video
- path: ruta al archivo dentro del proyecto

Ejemplo de salida
-----------------
video_id,patient_id,label,file_name,path
v0001,101,movimiento_A,101.mov,data/videos_GMs/movimiento_A/101.mov
v0002,101,movimiento_A,101.1.mov,data/videos_GMs/movimiento_A/101.1.mov
"""

import pandas as pd
from pathlib import Path

videos_root = Path("data/videos_GMs")

data = []
video_counter = 1

for label_folder in sorted(videos_root.iterdir()):

    if label_folder.is_dir():
        label = label_folder.name

        for video_path in sorted(label_folder.iterdir()):

            if video_path.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]:

                video_id = f"v{video_counter:04d}"

                # nombre sin extension
                name = video_path.stem

                # extraer patient_id
                patient_id = name.split(".")[0]

                data.append({
                    "video_id": video_id,
                    "patient_id": patient_id,
                    "label": label,
                    "file_name": video_path.name,
                    "path": str(video_path)
                })

                video_counter += 1

df = pd.DataFrame(data)

output_path = Path("data/dataset_index.csv")
df.to_csv(output_path, index=False)

print(f"Indice creado con {len(df)} videos")
print(f"Guardado en: {output_path}")

# pacientes únicos
unique_patients = sorted(df["patient_id"].unique())

print(f"\nPacientes únicos: {len(unique_patients)}")

# lista de pacientes
print("\nLista de pacientes:")
for pid in unique_patients:
    print(pid)

# videos por paciente
videos_por_paciente = df.groupby("patient_id").size()

print("\nVideos por paciente (primeros 10):")
print(videos_por_paciente.head(10))
