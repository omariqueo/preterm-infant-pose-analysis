from pathlib import Path

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles

# Inicialización de clases de MediaPipe
BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
RunningMode = vision.RunningMode

# Modelo
MODEL_PATH = "data/models/pose_landmarker_heavy.task"


def draw_landmarks_on_frame(frame, detection_result):
    annotated_image = frame.copy()

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(
        color=(0, 255, 0),
        thickness=2
    )

    for pose_landmarks in detection_result.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style,
        )

    return annotated_image


def procesar_video(video_path):

    print(f"Procesando {video_path.name}")

    # Cada proceso crea su propia instancia del modelo
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
    )

    pose_landmarker = PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * 0.5)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * 0.5)

    output_path = video_path.with_name(video_path.stem + "_pose.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (frame_width, frame_height),
    )

    frame_idx = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(
            frame,
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv2.INTER_AREA,
        )

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = int(frame_idx / fps * 1000)

        result = pose_landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        annotated_frame = draw_landmarks_on_frame(frame, result)

        out.write(annotated_frame)

        frame_idx += 1

    cap.release()
    out.release()

    print(f"{video_path.name} terminado.")