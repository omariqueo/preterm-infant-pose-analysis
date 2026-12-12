import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def overlay_activity_video(
    video_path,
    keypoints,
    threshold=None,
    threshold_percentile=25,
    output_path=None
):

    video_path = Path(video_path)

    if output_path is None:
        output_path = (
            video_path.parent /
            f"{video_path.stem}_activity_overlay.mp4"
        )

    # ==========================================
    # VELOCIDADES
    # ==========================================

    limb_indices = [
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_ANKLE,
        RIGHT_ANKLE
    ]

    limb_points = keypoints[:, limb_indices, :]

    limb_points_smooth = gaussian_filter1d(
        limb_points,
        sigma=1,
        axis=0
    )

    limb_points_xy = limb_points_smooth[:, :, :2]

    speeds = np.linalg.norm(
        np.diff(limb_points_xy, axis=0),
        axis=2
    )

    if threshold is None:
        noise_std = np.std(speeds[speeds < np.percentile(speeds, 20)])
        threshold = noise_std * 3

    activity = (
        speeds > threshold
    ).astype(int)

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

        if frame_idx >= len(activity):
            break

        current_speed = speeds[frame_idx]
        current_activity = activity[frame_idx]

        n_active = np.sum(current_activity)

        # ======================================
        # TEXTOS
        # ======================================

        # Panel de fondo
        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (15, 15),
            (430, 345),
            (0, 0, 0),
            -1
        )

        # Transparencia del panel
        alpha = 0.70
        frame = cv2.addWeighted(
            overlay,
            alpha,
            frame,
            1 - alpha,
            0
        )

        # Parámetros del texto
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        text_color = (255, 255, 255)

        # Threshold
        cv2.putText(
            frame,
            f"Threshold = {threshold:.4f}",
            (30, 50),
            font,
            font_scale,
            (0, 255, 0),
            thickness,
            cv2.LINE_AA
        )

        # Left Wrist
        cv2.putText(
            frame,
            f"LW = {current_speed[0]:.4f} | {current_activity[0]}",
            (30, 100),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

        # Right Wrist
        cv2.putText(
            frame,
            f"RW = {current_speed[1]:.4f} | {current_activity[1]}",
            (30, 150),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

        # Left Ankle
        cv2.putText(
            frame,
            f"LA = {current_speed[2]:.4f} | {current_activity[2]}",
            (30, 200),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

        # Right Ankle
        cv2.putText(
            frame,
            f"RA = {current_speed[3]:.4f} | {current_activity[3]}",
            (30, 250),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

        # Active limbs
        cv2.putText(
            frame,
            f"Active limbs = {n_active}",
            (30, 300),
            font,
            font_scale,
            (0, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        # Frame
        cv2.putText(
            frame,
            f"Frame = {frame_idx}",
            (30, 340),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA
        )

        writer.write(frame)

        frame_idx += 1

    cap.release()
    writer.release()

    print(f"Threshold = {threshold:.4f}")
    print(f"Video guardado en {output_path}")


if __name__ == "__main__":

    video_path = Path(
        "data/videos_GMs/Pobre_Repertorio/XXXXXX.mov"
    )

    keypoints_path = Path(
        "data/pose/keypoints/XXXXXX.npy"
    )

    keypoints = np.load(keypoints_path)

    overlay_activity_video(
        video_path,
        keypoints,
        threshold=0.0015
    )