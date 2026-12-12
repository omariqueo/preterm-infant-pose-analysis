import pandas as pd
import numpy as np
from pathlib import Path
from posture_classifier.mediapipe.pose_extraction import extract_pose

# Crear carpeta si no existe
Path("data/pose/keypoints").mkdir(parents=True, exist_ok=True)

dataset_path = Path("data/dataset_index.csv")
df = pd.read_csv(dataset_path)

# ----- Procesar todos los videos o solo los primeros para test ------
for _, row in df.head(5).iterrows():  # quitar .head(3) para procesar todo

    video_id = row["video_id"]
    video_path = row["path"]

    print(f"Procesando {video_id}...")

    keypoints = extract_pose(video_path, max_frames=600)

    np.save(f"data/pose/keypoints/{video_id}.npy", keypoints)

print("Extracción completa.")

# ----- Para procesar un video específico ------
# video_objetivo = "v0024"

# row = df[df["video_id"] == video_objetivo].iloc[0]

# video_id = row["video_id"]
# video_path = row["path"]

# print(f"Procesando {video_id}...")

# keypoints = extract_pose(video_path, max_frames=600)

# np.save(f"data/pose/keypoints/{video_id}.npy", keypoints)

# print("Extracción completa.")

