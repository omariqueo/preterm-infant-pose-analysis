import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from descriptors import (
    compute_rotation_signal,
    compute_rotation_features
)


if __name__ == "__main__":

    # ==========================
    # Videos representativos
    # ==========================
    videos = [
        ("Normal", "data/pose/keypoints/XXXXXX.npy"),
        ("Pobre-Repertorio", "data/pose/keypoints/XXXXXX.2.npy"),
        ("Sincrónico-Rígido", "data/pose/keypoints/XXXXXX.1.npy"),
    ]

    signals = []
    features_list = []

    # ==========================
    # Calcular señales
    # ==========================
    for label, keypoints_path in videos:

        keypoints = np.load(keypoints_path)

        rotation_t = compute_rotation_signal(keypoints)
        features = compute_rotation_features(rotation_t)

        signals.append(rotation_t)
        features_list.append(features)

    # ==========================
    # Escala global del eje Y
    # ==========================
    ymin = min(signal.min() for signal in signals)
    ymax = max(signal.max() for signal in signals)

    margin = 0.05 * (ymax - ymin)
    ymin -= margin
    ymax += margin

    # ==========================
    # Figura
    # ==========================
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=False,
        sharey=True
    )

    for ax, (label, _), rotation_t, features in zip(
        axes,
        videos,
        signals,
        features_list
    ):

        mean_rotation = np.mean(rotation_t)
        std_rotation = np.std(rotation_t)
        max_idx = np.argmax(rotation_t)

        ax.plot(
            rotation_t,
            linewidth=2,
            color="tab:blue"
        )

        ax.scatter(
            max_idx,
            rotation_t[max_idx],
            color="red",
            s=60,
            label="Maximum rotation"
        )

        ax.axhline(
            mean_rotation,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Mean"
        )

        ax.fill_between(
            np.arange(len(rotation_t)),
            mean_rotation - std_rotation,
            mean_rotation + std_rotation,
            color="gray",
            alpha=0.25,
            label="±1 standard deviation"
        )

        ax.set_ylim(ymin, ymax)

        ax.set_title(label, fontsize=12)
        ax.set_ylabel("Rotation")

        ax.text(
            0.01,
            0.98,
            f"Max = {features['max_rotation']:.3f}\n"
            f"SD = {features['std_rotation']:.3f}",
            transform=ax.transAxes,
            va="top",
            bbox=dict(
                facecolor="white",
                edgecolor="gray",
                alpha=0.9
            )
        )

    axes[-1].set_xlabel("Frame")

    # Una sola leyenda
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right"
    )

    plt.tight_layout()

    output_path = (
        Path(__file__).resolve().parents[1]
        / "descriptors_validation"
        / "rotation_validation.png"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()