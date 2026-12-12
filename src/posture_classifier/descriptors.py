import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

# Índices de MediaPipe
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


# ----------------------------
# ROTACIÓN (lo que ya tenías)
# ----------------------------
def compute_rotation_signal(keypoints):
    z_left = keypoints[:, LEFT_SHOULDER, 2]
    z_right = keypoints[:, RIGHT_SHOULDER, 2]
    rotation_t = np.abs(z_left - z_right)
    return rotation_t

def compute_rotation_features(rotation_t):
    return {
        "max_rotation": float(np.max(rotation_t)),
        "std_rotation": float(np.std(rotation_t)),
        "mean_rotation": float(np.mean(rotation_t)),
    }

# ----------------------------
# UTILIDADES GENÉRICAS para sincronía de piernas y brazos
# ----------------------------
def compute_speeds(p1, p2):
    vel_1 = np.diff(p1, axis=0)
    vel_2 = np.diff(p2, axis=0)

    speed_1 = np.linalg.norm(vel_1, axis=1)
    speed_2 = np.linalg.norm(vel_2, axis=1)

    return speed_1, speed_2


def compute_correlation(s1, s2):
    if np.std(s1) > 0 and np.std(s2) > 0:
        return float(np.corrcoef(s1, s2)[0, 1])
    return 0.0


def compute_diff_magnitude(s1, s2):
    return float(np.mean(np.abs(s1 - s2)))


def compute_angle_diff(p1_start, p1_end, p2_start, p2_end):
    v1 = p1_end - p1_start
    v2 = p2_end - p2_start

    angles = []

    for a, b in zip(v1, v2):
        norm1 = np.linalg.norm(a)
        norm2 = np.linalg.norm(b)

        if norm1 > 0 and norm2 > 0:
            cosang = np.dot(a, b) / (norm1 * norm2)
            cosang = np.clip(cosang, -1.0, 1.0)
            angle = np.arccos(cosang)
            angles.append(angle)

    return float(np.mean(angles)) if angles else 0.0

# ----------------------------
# MOVEMENT ENERGY
# ----------------------------
def compute_movement_energy(keypoints):
    kp = keypoints[:, :, :2]

    vel = np.diff(kp, axis=0)
    speed = np.linalg.norm(vel, axis=2)

    return float(np.mean(speed))


# ----------------------------
# BODY ACTIVATION
# ----------------------------
def compute_body_activation(keypoints, threshold=0.05):
    kp = keypoints[:, :, :2]

    vel = np.diff(kp, axis=0)
    speed = np.linalg.norm(vel, axis=2)

    active = speed > threshold

    return float(np.mean(active))


# ----------------------------
# COMPLEXITY (variabilidad)
# ----------------------------
def compute_complexity(keypoints):
    kp = keypoints[:, :, :2]

    vel = np.diff(kp, axis=0)
    speed = np.linalg.norm(vel, axis=2)

    return float(np.std(speed))


# ----------------------------
# GLOBAL SYNCHRONY
# ----------------------------
def compute_global_synchrony(keypoints):
    kp = keypoints[:, :, :2]

    # señales representativas
    joints = [
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_ANKLE,
        RIGHT_ANKLE
    ]

    signals = []

    for j in joints:
        vel = np.diff(kp[:, j], axis=0)
        speed = np.linalg.norm(vel, axis=1)
        signals.append(speed)

    corrs = []
    for i in range(len(signals)):
        for j in range(i + 1, len(signals)):
            s1, s2 = signals[i], signals[j]
            if np.std(s1) > 0 and np.std(s2) > 0:
                corrs.append(np.corrcoef(s1, s2)[0, 1])

    if len(corrs) == 0:
        return 0.0

    return float(np.mean(corrs))


# ----------------------------
# HIGH FREQUENCY ENERGY (tiritar)
# ----------------------------
def compute_high_freq_energy(keypoints):
    kp = keypoints[:, :, :2]

    joints = [
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_ANKLE,
        RIGHT_ANKLE
    ]

    energies = []

    for j in joints:
        vel = np.diff(kp[:, j], axis=0)
        speed = np.linalg.norm(vel, axis=1)

        if len(speed) < 10:
            continue

        fft = np.fft.fft(speed)
        power = np.abs(fft) ** 2

        # ignorar bajas frecuencias (primer 10%)
        cutoff = int(0.1 * len(power))
        high_freq_power = np.mean(power[cutoff:])

        energies.append(high_freq_power)

    if len(energies) == 0:
        return 0.0

    return float(np.mean(energies))

# ---------------------------------------------------------
# Tiempo de actividad
# ---------------------------------------------------------

def compute_activity_signal(
    keypoints,
    threshold=0.0015,
):
    """
    Retorna actividad binaria por extremidad.

    Output shape:
        (n_frames-1, 4)

    Columnas:
        0 = brazo izquierdo
        1 = brazo derecho
        2 = pierna izquierda
        3 = pierna derecha
    """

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

    activity = (speeds > threshold).astype(int)

    return activity, speeds

# ----------------------------
# JERK INDEX (tipo paper)
# ----------------------------
def compute_jerk_index(pos, active_mask, speed):

    # Suavizado opcional pero recomendable
    # pos = gaussian_filter1d(
    #     pos,
    #     sigma=1,
    #     axis=0
    # )

    # Diferencias sucesivas
    vel = np.diff(pos, axis=0)
    acc = np.diff(vel, axis=0)
    jerk = np.diff(acc, axis=0)

    # El jerk tiene longitud N-3
    active_mask_jerk = active_mask[:-2]

    if np.sum(active_mask_jerk) < 5:
        return 0.0

    jerk_active = jerk[active_mask_jerk]

    if len(jerk_active) == 0:
        return 0.0

    jerk_mag_sq = np.sum(jerk_active**2, axis=1)

    jerk_integral = np.sum(jerk_mag_sq)

    # Velocidad promedio durante actividad
    V = np.mean(speed[active_mask])

    if V < 1e-6:
        return 0.0

    return float(0.5 * jerk_integral / V)


def compute_jerk_features(keypoints):
    kp = keypoints[:, :, :2]

    # Usamos muñecas y tobillos (simple y robusto)
    left_arm = kp[:, LEFT_WRIST]
    right_arm = kp[:, RIGHT_WRIST]
    left_leg = kp[:, LEFT_ANKLE]
    right_leg = kp[:, RIGHT_ANKLE]

    activity, speeds = compute_activity_signal(keypoints)

    jerk_left_arm = compute_jerk_index(left_arm, activity[:, 0], speeds[:, 0])
    jerk_right_arm = compute_jerk_index(right_arm, activity[:, 1], speeds[:, 1])
    jerk_left_leg = compute_jerk_index(left_leg, activity[:, 2], speeds[:, 2])
    jerk_right_leg = compute_jerk_index(right_leg, activity[:, 3], speeds[:, 3])

    jerk_arms = np.mean([
        jerk_left_arm,
        jerk_right_arm
    ])

    jerk_legs = np.mean([
        jerk_left_leg,
        jerk_right_leg
    ])

    jerks = [
        jerk_left_arm,
        jerk_right_arm,
        jerk_left_leg,
        jerk_right_leg
    ]

    return {
        "jerk_arms": float(jerk_arms),
        "jerk_legs": float(jerk_legs)
    }

# ----------------------------
# PIERNAS
# ----------------------------
def compute_leg_synchrony(keypoints):
    kp = keypoints[:, :, :2]

    l_hip = kp[:, LEFT_HIP]
    r_hip = kp[:, RIGHT_HIP]
    l_knee = kp[:, LEFT_KNEE]
    r_knee = kp[:, RIGHT_KNEE]
    l_ankle = kp[:, LEFT_ANKLE]
    r_ankle = kp[:, RIGHT_ANKLE]

    speed_l, speed_r = compute_speeds(l_knee, r_knee)

    return {
        "leg_sync_corr": compute_correlation(speed_l, speed_r),
        "leg_sync_diff": compute_diff_magnitude(speed_l, speed_r),
        "leg_sync_angle": compute_angle_diff(l_hip, l_ankle, r_hip, r_ankle),
    }


# ----------------------------
# BRAZOS
# ----------------------------
def compute_arm_synchrony(keypoints):
    kp = keypoints[:, :, :2]

    l_shoulder = kp[:, LEFT_SHOULDER]
    r_shoulder = kp[:, RIGHT_SHOULDER]
    l_elbow = kp[:, LEFT_ELBOW]
    r_elbow = kp[:, RIGHT_ELBOW]
    l_wrist = kp[:, LEFT_WRIST]
    r_wrist = kp[:, RIGHT_WRIST]

    speed_l, speed_r = compute_speeds(l_elbow, r_elbow)

    return {
        "arm_sync_corr": compute_correlation(speed_l, speed_r),
        "arm_sync_diff": compute_diff_magnitude(speed_l, speed_r),
        "arm_sync_angle": compute_angle_diff(l_shoulder, l_wrist, r_shoulder, r_wrist),
    }

# ----------------------------
# Elevación de Rodillas (profundidad Z)
# ----------------------------

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import pearsonr


# =========================================================
# DESCRIPTORES DE RODILLAS PARA GMA
# =========================================================
#
# Pensado especialmente para:
#
# - Sincrónico rígido
# - Pobre repertorio
# - Movimiento normal
#
# Utiliza únicamente coordenadas Z de rodillas.
#
# Convención:
# z más negativo = más cerca de cámara = más levantado
#
# =========================================================


# ---------------------------------------------------------
# UTILIDAD
# ---------------------------------------------------------

def smooth_signal(signal, window=11, poly=2):

    signal = np.asarray(signal)

    if len(signal) < window:
        return signal

    return savgol_filter(signal, window, poly)


# ---------------------------------------------------------
# SEGMENTOS BOOLEANOS
# ---------------------------------------------------------

def longest_true_segment(boolean_signal):

    max_len = 0
    current = 0

    for val in boolean_signal:

        if val:
            current += 1
            max_len = max(max_len, current)

        else:
            current = 0

    return max_len

# ---------------------------------------------------------
# FUNCIÓN PRINCIPAL
# ---------------------------------------------------------

def extract_knee_descriptors(keypoints):

    # =====================================================
    # PREPARACIÓN
    # =====================================================

    left_knee_z = keypoints[:, LEFT_KNEE, 2]
    right_knee_z = keypoints[:, RIGHT_KNEE, 2]

    zL = smooth_signal(left_knee_z)
    zR = smooth_signal(right_knee_z)

    zL = np.asarray(zL)
    zR = np.asarray(zR)

    n = len(zL)

    # =====================================================
    # VELOCIDADES
    # =====================================================

    vL = np.diff(zL)
    vR = np.diff(zR)

    # =====================================================
    # MOVIMIENTO GLOBAL
    # =====================================================

    global_z = (zL + zR) / 2

    # =====================================================
    # DIFERENCIA ENTRE RODILLAS
    # =====================================================

    diff_z = np.abs(zL - zR)

    # =====================================================
    # 1. CORRELACIÓN BILATERAL
    # =====================================================

    if np.std(zL) < 1e-6 or np.std(zR) < 1e-6:
        corr_lr = 0

    else:
        corr_lr, _ = pearsonr(zL, zR)

    # =====================================================
    # 2. CORRELACIÓN DE VELOCIDADES
    # =====================================================

    if np.std(vL) < 1e-6 or np.std(vR) < 1e-6:
        vel_corr = 0

    else:
        vel_corr, _ = pearsonr(vL, vR)

    # =====================================================
    # 3. ENERGÍA INDIVIDUAL
    # =====================================================

    energy_L = np.mean(vL ** 2)
    energy_R = np.mean(vR ** 2)

    # =====================================================
    # 4. ENERGÍA GLOBAL SINCRONIZADA
    # =====================================================

    global_velocity = np.diff(global_z)

    global_energy = np.mean(
        global_velocity ** 2
    )

    # =====================================================
    # 5. ASIMETRÍA DE ENERGÍA
    # =====================================================

    min_energy = min(energy_L, energy_R)

    if min_energy < 1e-6:
        dominance_ratio = 999

    else:
        dominance_ratio = (
            max(energy_L, energy_R)
            /
            min_energy
        )

    # =====================================================
    # 6. DIFERENCIA PROMEDIO ENTRE RODILLAS
    # =====================================================

    mean_difference = np.mean(diff_z)

    # =====================================================
    # 7. VARIABILIDAD DE DIFERENCIA
    # =====================================================

    std_difference = np.std(diff_z)

    # =====================================================
    # 8. LEVANTAMIENTO GLOBAL
    # =====================================================
    #
    # z negativo = más levantado
    #
    # invertimos signo para que:
    #
    # más alto = más levantamiento
    #
    # =====================================================

    mean_lift = -np.mean(global_z)

    # =====================================================
    # 9. LEVANTAMIENTO MÁXIMO
    # =====================================================

    max_lift = -np.min(global_z)

    # =====================================================
    # 10. TIEMPO SUSPENDIDO
    # =====================================================

    #
    # threshold dinámico:
    # percentil 25 de z
    #
    # más negativo = más elevado
    #

    lift_threshold = np.percentile(
        global_z,
        25
    )

    suspended_frames = (
        global_z < lift_threshold
    )

    suspended_ratio = np.mean(
        suspended_frames
    )

    # =====================================================
    # 11. PERSISTENCIA DE SUSPENSIÓN
    # =====================================================

    longest_suspension = (
        longest_true_segment(
            suspended_frames
        ) / n
    )

    # =====================================================
    # 12. SINCRONÍA RÍGIDA
    # =====================================================

    #
    # piernas:
    # - cercanas entre sí
    # - levantadas simultáneamente
    #

    sync_threshold = np.percentile(
        diff_z,
        30
    )

    rigid_sync_frames = (
        (diff_z < sync_threshold)
        &
        (global_z < lift_threshold)
    )

    rigid_sync_ratio = np.mean(
        rigid_sync_frames
    )

    # =====================================================
    # 13. PERSISTENCIA SINCRÓNICA
    # =====================================================

    rigid_sync_persistence = (
        longest_true_segment(
            rigid_sync_frames
        ) / n
    )

    # =====================================================
    # 14. ENTROPÍA SIMPLE
    # =====================================================

    #
    # menor entropía:
    # movimiento más repetitivo/rígido
    #

    hist, _ = np.histogram(
        global_z,
        bins=30,
        density=True
    )

    hist = hist + 1e-8

    entropy = -np.sum(
        hist * np.log(hist)
    )

    # =====================================================
    # 15. RANGO GLOBAL
    # =====================================================

    movement_range = (
        np.max(global_z)
        -
        np.min(global_z)
    )

    # =====================================================
    # SCORES CLÍNICOS
    # =====================================================

    # -----------------------------------------------------
    # SCORE SINCRÓNICO RÍGIDO
    # -----------------------------------------------------

    rigid_sync_score = (
        0.25 * max(0, corr_lr)
        +
        0.20 * max(0, vel_corr)
        +
        0.20 * global_energy
        +
        0.20 * rigid_sync_ratio
        +
        0.15 * rigid_sync_persistence
    )

    # -----------------------------------------------------
    # SCORE POBRE REPERTORIO
    # -----------------------------------------------------

    poor_repertoire_score = (
        0.40 * dominance_ratio
        +
        0.30 * mean_difference
        +
        0.20 * std_difference
        +
        0.10 * (1 - max(0, corr_lr))
    )

    # =====================================================
    # RESULTADOS
    # =====================================================

    results = {

        # -------------------------------------------------
        # sincronía
        # -------------------------------------------------

        "corr_lr": float(corr_lr),
        "vel_corr": float(vel_corr),

        # -------------------------------------------------
        # energía
        # -------------------------------------------------

        "energy_L": float(energy_L),
        "energy_R": float(energy_R),
        "global_energy": float(global_energy),

        # -------------------------------------------------
        # asimetría
        # -------------------------------------------------

        "dominance_ratio": float(dominance_ratio),
        "mean_difference": float(mean_difference),
        "std_difference": float(std_difference),

        # -------------------------------------------------
        # levantamiento
        # -------------------------------------------------

        "mean_lift": float(mean_lift),
        "max_lift": float(max_lift),

        # -------------------------------------------------
        # suspensión
        # -------------------------------------------------

        "suspended_ratio": float(suspended_ratio),
        "longest_suspension": float(longest_suspension),

        # -------------------------------------------------
        # sincronía rígida
        # -------------------------------------------------

        "rigid_sync_ratio": float(rigid_sync_ratio),
        "rigid_sync_persistence":
            float(rigid_sync_persistence),

        # -------------------------------------------------
        # complejidad
        # -------------------------------------------------

        "entropy": float(entropy),

        # -------------------------------------------------
        # amplitud
        # -------------------------------------------------

        "movement_range": float(movement_range),

        # -------------------------------------------------
        # scores finales
        # -------------------------------------------------

        "rigid_sync_score":
            float(rigid_sync_score),

        "poor_repertoire_score":
            float(poor_repertoire_score)
    }

    return results

# --- Simetría de Ángulos de Rodillas ---
import numpy as np

def mean_knee_symmetry(keypoints):
    """
    Descriptor de simetría promedio de rodillas.

    Parameters
    ----------
    keypoints : ndarray
        Shape (n_frames, n_keypoints, n_features).
        Solo se utilizan las coordenadas x,y.

    Returns
    -------
    float
        Diferencia angular promedio entre ambas rodillas.
    """

    # Solo coordenadas x,y
    xy = keypoints[:, :, :2]

    l_hip   = xy[:, 23]
    r_hip   = xy[:, 24]

    l_knee  = xy[:, 25]
    r_knee  = xy[:, 26]

    l_ankle = xy[:, 27]
    r_ankle = xy[:, 28]

    # Vectores según el paper
    l_v1 = l_knee - l_hip
    l_v2 = l_ankle - l_knee

    r_v1 = r_knee - r_hip
    r_v2 = r_ankle - r_knee

    # Ángulo rodilla izquierda
    l_dot = np.sum(l_v1 * l_v2, axis=1)

    l_norm1 = np.linalg.norm(l_v1, axis=1)
    l_norm2 = np.linalg.norm(l_v2, axis=1)

    l_cos = l_dot / (l_norm1 * l_norm2 + 1e-8)
    l_cos = np.clip(l_cos, -1.0, 1.0)

    l_angle = np.degrees(np.arccos(l_cos))

    # Ángulo rodilla derecha
    r_dot = np.sum(r_v1 * r_v2, axis=1)

    r_norm1 = np.linalg.norm(r_v1, axis=1)
    r_norm2 = np.linalg.norm(r_v2, axis=1)

    r_cos = r_dot / (r_norm1 * r_norm2 + 1e-8)
    r_cos = np.clip(r_cos, -1.0, 1.0)

    r_angle = np.degrees(np.arccos(r_cos))

    # Simetría frame a frame
    symmetry = np.abs(l_angle - r_angle)

    # Descriptor final
    return np.mean(symmetry)

# ----------------------------
# DESCRIPTORES GLOBALES
# ----------------------------
def compute_descriptors(keypoints):
    rotation_t = compute_rotation_signal(keypoints)
    rotation_features = compute_rotation_features(rotation_t)

    leg_sync = compute_leg_synchrony(keypoints)
    arm_sync = compute_arm_synchrony(keypoints)

    jerk_features = compute_jerk_features(keypoints)

    movement_energy = compute_movement_energy(keypoints)
    body_activation = compute_body_activation(keypoints)
    complexity = compute_complexity(keypoints)
    global_sync = compute_global_synchrony(keypoints)
    high_freq_energy = compute_high_freq_energy(keypoints)

    knee_features = extract_knee_descriptors(keypoints)

    activity, _ = compute_activity_signal(keypoints)
    n_active_limbs = activity.sum(axis=1)
    inactive_ratio = np.mean(n_active_limbs == 0)
    mean_active_limbs = np.mean(n_active_limbs)

    knee_angle_symmetry = mean_knee_symmetry(keypoints)

    # =====================================================
    # RETURN FINAL
    # =====================================================

    return {

        # existentes
        **rotation_features,
        **leg_sync,
        **arm_sync,
        **jerk_features,

        "movement_energy": movement_energy,
        "body_activation": body_activation,
        "complexity": complexity,
        "global_synchrony": global_sync,
        "high_freq_energy": high_freq_energy,

        # nuevos descriptores rodillas
        **knee_features,

        "mean_active_limbs": float(mean_active_limbs),
        "inactive_ratio": float(inactive_ratio),
        "knee_angle_symmetry": float(knee_angle_symmetry)
    }


# ----------------------------
# USO
# ----------------------------
# data_dir = Path("data/pose/keypoints")

# for file_path in data_dir.glob("*.npy"):
#     keypoints = np.load(file_path)
#     features = compute_descriptors(keypoints)

#     print(f"Features ({file_path.stem}):", features)
