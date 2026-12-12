# pose_extraction.py
import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Inicialización de clases de MediaPipe
BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
RunningMode = vision.RunningMode

# Ruta al modelo (lite, full o heavy)
MODEL_PATH = "data/models/pose_landmarker_heavy.task"

def extract_pose(video_path, max_frames=None):
    """
    Extrae los keypoints de pose de un video usando MediaPipe PoseLandmarker en modo VIDEO.
    
    Args:
        video_path (str or Path): Ruta al video a procesar.
        max_frames (int, optional): Número máximo de frames a procesar. Si None, se procesan todos.

    Returns:
        np.ndarray: Array de forma (n_frames, 33, 5) con keypoints [x, y, z, visibility, presence].
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se pudo abrir el video: {video_path}")
    
    keypoints = []

    # Obtener FPS para calcular timestamp
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # fallback si no se detecta correctamente

    # Inicializar PoseLandmarker en modo VIDEO
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO
    )
    pose_landmarker = PoseLandmarker.create_from_options(options)

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # 🔴 cortar aquí
        if max_frames is not None and frame_idx >= max_frames:
            break

        print(f"Procesando frame {frame_idx}...")

        # Convertir BGR a RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Crear objeto mp.Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Calcular timestamp en ms
        timestamp_ms = int((frame_idx / fps) * 1000)

        # Detectar pose
        frame_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)

        # Extraer keypoints
        # pose_landmarks = [[NormalizedLandmark(...), ...] ...] (coordenadas normalizadas)
        # world_pose_landmarks = [[Landmark(...), ...] ...] (coordenadas en el mundo real)
        if frame_result.pose_landmarks:
            # Extraemos los keypoints de una pose
            pose_kpts = [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in frame_result.pose_landmarks[0]] # El [0] es para acceder al primer (y único) bebé.
            keypoints.append(pose_kpts)
        else:
            keypoints.append(np.zeros((33, 5)))

        frame_idx += 1

    cap.release()
    pose_landmarker.close()

    return np.array(keypoints)