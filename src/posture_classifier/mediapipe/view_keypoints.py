import numpy as np
from pathlib import Path

# Supongamos que guardaste los keypoints como:
file_path = Path("data/pose/keypoints/XXXXXX.npy")

# Cargar el archivo
keypoints = np.load(file_path)

# Revisar información general
# print("Forma del array:", keypoints.shape)  # (n_frames, 33, 5)
# print("Tipo de datos:", keypoints.dtype)

# Ver los primeros keypoints del primer frame
# print("Primer frame:")
# print(keypoints[0])

id = 0
for frame in keypoints:
    if id < 1000:
        print(f"Frame {id}: Rodilla izquierda - {frame[25]}")
        print(f"Frame {id}: Rodilla derecha - {frame[26]}")
        id += 1
    else:
        break

# id = 0
# for frame in keypoints:
#     print(f"Frame {id}: Hombro izquierdo - {frame[11]}")
#     id += 1

# print("Hombro izquierdo del frame 141: ", keypoints[141, 11])
# print("Hombro derecho del frame 141: ", keypoints[141, 12])
