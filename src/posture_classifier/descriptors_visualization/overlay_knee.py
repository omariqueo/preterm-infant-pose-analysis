import cv2
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr
import sys

sys.path.append(
    str(Path(__file__).resolve().parents[1])
)

from descriptors import smooth_signal

LEFT_KNEE = 25
RIGHT_KNEE = 26


def overlay_corr_lr_video(
    video_path,
    keypoints,
    output_path=None
):

    video_path = Path(video_path)

    if output_path is None:
        output_path = (
            video_path.parent /
            f"{video_path.stem}_corr_lr_overlay.mp4"
        )

    # ==========================================
    # SEÑALES
    # ==========================================

    left_knee_z = keypoints[:, LEFT_KNEE, 2]
    right_knee_z = keypoints[:, RIGHT_KNEE, 2]

    zL = smooth_signal(left_knee_z)
    zR = smooth_signal(right_knee_z)

    if np.std(zL) < 1e-6 or np.std(zR) < 1e-6:
        corr_lr = 0
    else:
        corr_lr, _ = pearsonr(zL, zR)

    # ==========================================
    # VIDEO
    # ==========================================

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    frame_idx = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_idx >= len(zL):
            break

        current_zL = zL[frame_idx]
        current_zR = zR[frame_idx]

        # ======================================
        # TEXTOS
        # ======================================

        cv2.putText(
            frame,
            f"corr_lr = {corr_lr:.3f}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"zL = {current_zL:.4f}",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"zR = {current_zR:.4f}",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"|zL-zR| = {abs(current_zL-current_zR):.4f}",
            (30, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Frame = {frame_idx}",
            (30, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        writer.write(frame)

        frame_idx += 1

    cap.release()
    writer.release()

    print(f"corr_lr = {corr_lr:.4f}")
    print(f"Video guardado en {output_path}")

if __name__ == "__main__":
    video_path = Path("data/videos_GMs/Sincronico_Rigido/XXXXXX.mov")
    keypoints_path = Path("data/pose/keypoints/XXXXXX.npy")

    keypoints = np.load(keypoints_path)

    overlay_corr_lr_video(video_path, keypoints)