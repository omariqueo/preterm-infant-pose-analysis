import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from descriptors import compute_activity_signal


# =========================================================
# CONFIGURACIÓN
# =========================================================

videos = [
    ("Normal", "data/pose/keypoints/XXXXXX.npy"),
    ("Pobre-Repertorio", "data/pose/keypoints/XXXXXX.2.npy"),
    ("Sincrónico-Rígido", "data/pose/keypoints/XXXXXX.1.npy"),
]


limb_names = [
    "Left arm",
    "Right arm",
    "Left leg",
    "Right leg"
]


# =========================================================
# PROCESAMIENTO
# =========================================================

results = []

# Primero cargar señales
for label, path in videos:

    keypoints = np.load(path)

    activity, speeds = compute_activity_signal(
        keypoints
    )

    results.append(
        {
            "label": label,
            "activity": activity
        }
    )


# Buscar duración común
min_frames = min(
    r["activity"].shape[0]
    for r in results
)


# Recortar y calcular descriptores
for result in results:

    activity = result["activity"][:min_frames]

    n_active_limbs = activity.sum(axis=1)

    result["activity"] = activity

    result["inactive_ratio"] = np.mean(
        n_active_limbs == 0
    )

    result["mean_active_limbs"] = np.mean(
        n_active_limbs
    )


# =========================================================
# VISUALIZACIÓN
# =========================================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(14, 8)
)


for ax, result in zip(
        axes,
        results):

    activity = result["activity"]

    im = ax.imshow(
        activity.T,
        aspect="auto",
        interpolation="nearest",
        cmap="gray_r",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        result["label"]
    )

    ax.set_ylabel(
        "Limb"
    )

    ax.set_yticks(
        np.arange(4)
    )

    ax.set_yticklabels(
        limb_names
    )

    ax.text(
        0.02,
        0.95,
        f"Mean active limbs = "
        f"{result['mean_active_limbs']:.2f}\n"
        f"Inactive ratio = "
        f"{result['inactive_ratio']:.2f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(
            facecolor="white",
            edgecolor="gray",
            alpha=0.9
        )
    )


axes[-1].set_xlabel(
    "Frame"
)


plt.tight_layout()


output_path = (
    Path(__file__).resolve().parents[1]
    / "descriptors_validation"
    / "activity_signal_validation.png"
)


output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)


plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)


plt.show()