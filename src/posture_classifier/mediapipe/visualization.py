from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
import os

from mediapipe.tasks.python import vision
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles

# Inicialización de clases de MediaPipe
BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
RunningMode = vision.RunningMode

# ----------- FUNCIÓN DE DIBUJO -----------
def draw_landmarks_on_frame(frame, detection_result):
    annotated_image = frame.copy()

    pose_landmark_style = drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in detection_result.pose_landmarks:
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style
        )

    return annotated_image


# ----------- CONFIGURAR MODELO -----------
MODEL_PATH = "data/models/pose_landmarker_heavy.task"  # descarga este modelo

# Inicializar PoseLandmarker en modo VIDEO
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO
)
pose_landmarker = PoseLandmarker.create_from_options(options)


# ----------- LEER VIDEO -----------
video_path = Path("data/videos_GMs/Normal/XXXXXXX.MOV") 

cap = cv2.VideoCapture(video_path)
print("Se leyó el video:", video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
frame_idx = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    print(f"Procesando frame {frame_idx} (FPS: {fps:.2f})")

    # Redimensionar el frame (ejemplo: a la mitad del tamaño original)
    frame = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    # Convertir BGR -> RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Crear objeto MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Timestamp en ms
    timestamp_ms = int((frame_idx / fps) * 1000)

    # Detectar pose
    result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)

    # Dibujar landmarks
    annotated_frame = draw_landmarks_on_frame(frame, result)

    # Mostrar
    cv2.imshow("Pose Estimation", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC para salir
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()