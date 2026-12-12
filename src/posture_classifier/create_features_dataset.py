import pandas as pd
import numpy as np
from pathlib import Path
from descriptors import compute_descriptors

# ===== CARGAR INDEX =====
df_index = pd.read_csv("data/dataset_index.csv")

features_list = []

for _, row in df_index.iterrows():

    video_id = row["video_id"]
    patient_id = row["patient_id"]
    label = row["label"]

    keypoints_path = Path(f"data/pose/keypoints/{video_id}.npy")

    if not keypoints_path.exists():
        print(f"⚠️ No existe: {keypoints_path}")
        continue

    keypoints = np.load(keypoints_path)

    descriptors = compute_descriptors(keypoints)

    features_row = {
        "video_id": video_id,
        "patient_id": patient_id,
        "label": label,
        **descriptors
    }

    features_list.append(features_row)

# ===== DATASET FINAL =====
df_features = pd.DataFrame(features_list)

output_path = "data/features_dataset.csv"
df_features.to_csv(output_path, index=False)

print(f"✅ Dataset creado con {len(df_features)} muestras")
print(df_features.head())
