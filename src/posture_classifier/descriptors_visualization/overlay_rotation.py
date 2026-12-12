import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from descriptors import compute_rotation_signal


def overlay_rotation_video(
    video_path,
    keypoints,
    output_path=None
):
    """
    Superpone el valor de rotación de hombros sobre el video.
    """

    video_path = Path(video_path)

    if output_path is None:
        output_path = video_path.parent / f"{video_path.stem}_rotation_overlay.mp4"

    # Señal temporal
    rotation_t = compute_rotation_signal(keypoints)

    # Abrir video
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el video: {video_path}")

    # Propiedades
    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Writer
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

        # Evitar overflow si video y señal no coinciden exactamente
        if frame_idx >= len(rotation_t):
            break

        rotation_value = rotation_t[frame_idx]

        # Texto
        text = f"Shoulder rotation: {rotation_value:.4f}"

        cv2.putText(
            frame,
            text,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        # Frame index
        cv2.putText(
            frame,
            f"Frame: {frame_idx}",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        writer.write(frame)

        frame_idx += 1

    cap.release()
    writer.release()

    print(f"Video guardado en: {output_path}")


if __name__ == "__main__":
    video_path = Path("data/videos_GMs/Normal/XXXXXX.mov")
    keypoints_path = Path("data/pose/keypoints/XXXXXX.npy")

    keypoints = np.load(keypoints_path)

    overlay_rotation_video(video_path, keypoints)