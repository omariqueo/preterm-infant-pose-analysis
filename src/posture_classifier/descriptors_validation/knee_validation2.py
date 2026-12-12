import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from descriptors import smooth_signal

# ==========================
# KEYPOINTS
# ==========================

LEFT_KNEE = 25
RIGHT_KNEE = 26

# ==========================
# VIDEOS REPRESENTATIVOS
# ==========================

videos = [
    ("Normal", "data/pose/keypoints/XXXXXX.npy"),
    ("Pobre-Repertorio", "data/pose/keypoints/XXXXXX.2.npy"),
    ("Sincrónico-Rígido", "data/pose/keypoints/XXXXXX.1.npy"),
]

signals = []
descriptors = []

# ==========================================================
# CALCULAR SEÑALES
# ==========================================================

for _, keypoints_path in videos:

    keypoints = np.load(keypoints_path)

    zL = smooth_signal(keypoints[:, LEFT_KNEE, 2])
    zR = smooth_signal(keypoints[:, RIGHT_KNEE, 2])

    global_z = (zL + zR) / 2

    movement_range = np.max(global_z) - np.min(global_z)
    max_lift = -np.min(global_z)

    signals.append(global_z)

    descriptors.append({
        "movement_range": movement_range,
        "max_lift": max_lift
    })

# ==========================================================
# ESCALA COMÚN
# ==========================================================

ymin = min(signal.min() for signal in signals)
ymax = max(signal.max() for signal in signals)

margin = 0.05 * (ymax - ymin)

ymin -= margin
ymax += margin

# ==========================================================
# FIGURA
# ==========================================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(12, 9),
    sharex=False,
    sharey=True
)

for ax, signal, desc, (label, _) in zip(
        axes,
        signals,
        descriptors,
        videos):

    mean_signal = np.mean(signal)
    std_signal = np.std(signal)

    max_idx = np.argmin(signal)      # mínimo Z = mayor levantamiento

    ax.plot(
        signal,
        linewidth=2
    )

    ax.scatter(
        max_idx,
        signal[max_idx],
        color="red",
        s=60,
        label="Maximum lift"
    )

    ax.axhline(
        mean_signal,
        linestyle="--",
        color="black",
        linewidth=1
    )

    ax.fill_between(
        np.arange(len(signal)),
        mean_signal - std_signal,
        mean_signal + std_signal,
        alpha=0.25,
        color="gray"
    )

    ax.set_ylim(ymin, ymax)
    ax.invert_yaxis()   # El levantamiento aparece hacia arriba

    ax.set_title(label)

    ax.set_ylabel("Knee elevation (higher = more lifted)")

    ax.text(
        0.02,
        0.98,
        f"Knee descriptors\n"
        f"Max lift = {desc['max_lift']:.3f}\n"
        f"Range = {desc['movement_range']:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox=dict(
            facecolor="white",
            edgecolor="gray",
            alpha=0.9
        )
    )

axes[-1].set_xlabel("Frame")

plt.tight_layout()

output_path = (
    Path(__file__).resolve().parents[1]
    / "descriptors_validation"
    / "knee_validation.png"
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