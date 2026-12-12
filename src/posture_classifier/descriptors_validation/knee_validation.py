import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================
# CONFIGURACIÓN
# =====================================

LEFT_KNEE = 25
RIGHT_KNEE = 26

# =====================================
# CARGAR KEYPOINTS
# =====================================

video_path = Path("data/videos_GMs/Pobre_Repertorio/XXXXXX.mov")
keypoints_path = Path("data/pose/keypoints/XXXXXX.npy")

keypoints = np.load(keypoints_path)

print("Shape:", keypoints.shape)

# =========================================================
# EXTRAER PROFUNDIDAD Z
# =========================================================

left_knee = keypoints[:, LEFT_KNEE, :]
right_knee = keypoints[:, RIGHT_KNEE, :]

# =========================================================
# EXTRAER PROFUNDIDAD Z DIRECTA
# SIN NORMALIZACIÓN
# SIN SUAVIZADO
# =========================================================

left_z = left_knee[:, 2]
right_z = right_knee[:, 2]

# =========================================================
# RODILLA GLOBAL
# =========================================================

knee_z = (
    left_z + right_z
) / 2

# =========================================================
# DIFERENCIA ENTRE RODILLAS
# =========================================================

knee_difference = np.abs(
    left_z - right_z
)

# =========================================================
# MÉTRICAS
# =========================================================

# ---- Simetría ----

correlation = np.corrcoef(
    left_z,
    right_z
)[0,1]

mean_difference = np.mean(knee_difference)

# ---- Movimiento rodilla ----

knee_std = np.std(knee_z)

knee_range = (
    np.max(knee_z)
    - np.min(knee_z)
)

knee_velocity = np.diff(knee_z)

knee_energy = np.sum(
    knee_velocity ** 2
)

# =========================================================
# MOSTRAR MÉTRICAS
# =========================================================

print("\n========= MÉTRICAS =========")

print(f"Correlación L-R: {correlation:.4f}")

print(f"Diferencia promedio L-R: {mean_difference:.4f}")

print(f"STD rodilla: {knee_std:.4f}")

print(f"Rango rodilla: {knee_range:.4f}")

print(f"Energía rodilla: {knee_energy:.4f}")

# =========================================================
# VISUALIZACIÓN
# =========================================================

fig, ax = plt.subplots(
    3,
    1,
    figsize=(16,10)
)

# =========================================================
# 1. RODILLAS INDIVIDUALES
# =========================================================

ax[0].plot(
    left_z,
    label="Left knee Z"
)

ax[0].plot(
    right_z,
    label="Right knee Z"
)

ax[0].set_title(
    "Profundidad individual de rodillas"
)

ax[0].set_ylabel("Z")

ax[0].legend()

ax[0].grid(True)

# =========================================================
# 2. RODILLA GLOBAL
# =========================================================

ax[1].plot(
    knee_z,
    linewidth=2
)

ax[1].set_title(
    "Movimiento global de rodillas"
)

ax[1].set_ylabel("Rodilla Z")

ax[1].grid(True)

# =========================================================
# 3. DIFERENCIA ENTRE RODILLAS
# =========================================================

ax[2].plot(
    knee_difference,
    color="red"
)

ax[2].set_title(
    "Diferencia absoluta entre rodillas"
)

ax[2].set_xlabel("Frames")

ax[2].set_ylabel("|Left - Right|")

ax[2].grid(True)

# =========================================================
# TEXTO MÉTRICAS
# =========================================================

metrics_text = (
    f"Corr L-R: {correlation:.3f}\n"
    f"Dif promedio: {mean_difference:.3f}\n"
    f"STD rodilla: {knee_std:.3f}\n"
    f"Rango rodilla: {knee_range:.3f}\n"
    f"Energía rodilla: {knee_energy:.3f}"
)

fig.text(
    0.82,
    0.55,
    metrics_text,
    fontsize=11,
    bbox=dict(facecolor='white')
)

plt.tight_layout()

plt.show()