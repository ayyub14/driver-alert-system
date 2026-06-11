"""
utils/drowsiness_detector.py
─────────────────────────────
Real-time drowsiness detection using:
  1. Eye Aspect Ratio (EAR)  — Soukupova & Cech (2016)
  2. Head Pose Estimation     — solvePnP with 3D face model
  3. PERCLOS metric           — % of frames eyes are closed

Landmark detection: dlib 68-point predictor OR OpenCV DNN face detector
with a lightweight fallback when dlib shape predictor file is missing.
"""

import cv2
import numpy as np
import time
from collections import deque

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False

try:
    from imutils import face_utils
    IMUTILS_AVAILABLE = True
except ImportError:
    IMUTILS_AVAILABLE = False

from scipy.spatial import distance as dist


# ── Constants ─────────────────────────────────────────────────────────────────
EAR_THRESHOLD        = 0.25   # below this → eye considered closed
EAR_CONSEC_FRAMES    = 20     # consecutive closed frames → drowsy alert
HEAD_PITCH_THRESHOLD = 20.0   # degrees downward head tilt → nodding
HEAD_YAW_THRESHOLD   = 35.0   # degrees horizontal tilt → distracted
PERCLOS_WINDOW       = 90     # frames window for PERCLOS (≈3s at 30fps)
PERCLOS_THRESHOLD    = 0.40   # 40% of window with closed eyes → danger

# dlib landmark indices
LEFT_EYE_IDX  = list(range(36, 42))
RIGHT_EYE_IDX = list(range(42, 48))
NOSE_IDX      = [30]
JAW_IDX       = [0, 16]
BROW_IDX      = [17, 26]
CHIN_IDX      = [8]
MOUTH_IDX     = list(range(48, 68))


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Returns value in [0,1]. Typical open eye: ~0.3. Closed: < 0.25.
    """
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def get_head_pose(landmarks: np.ndarray, frame_shape: tuple):
    """
    Estimates head pitch and yaw using solvePnP.
    Returns (pitch_deg, yaw_deg).
    """
    h, w = frame_shape[:2]

    # 3D reference face model points (canonical)
    model_points = np.array([
        (0.0,    0.0,    0.0),    # Nose tip         [30]
        (0.0,   -330.0, -65.0),   # Chin              [8]
        (-225.0, 170.0, -135.0),  # Left eye corner  [36]
        (225.0,  170.0, -135.0),  # Right eye corner [45]
        (-150.0,-150.0, -125.0),  # Left mouth corner[48]
        (150.0, -150.0, -125.0),  # Right mouth corner[54]
    ], dtype=np.float64)

    # Corresponding 2D landmark indices
    lm_indices = [30, 8, 36, 45, 48, 54]
    image_points = np.array(
        [landmarks[i] for i in lm_indices], dtype=np.float64
    )

    focal  = w
    center = (w / 2.0, h / 2.0)
    cam_matrix = np.array([
        [focal, 0,     center[0]],
        [0,     focal, center[1]],
        [0,     0,     1        ]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))

    success, rvec, tvec = cv2.solvePnP(
        model_points, image_points, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch = angles[0] * 360   # degrees
    yaw   = angles[1] * 360
    return pitch, yaw


class DrowsinessDetector:
    """
    Full pipeline:
      frame → face detect → landmarks → EAR + head pose → alert level
    """

    def __init__(self, shape_predictor_path: str = None):
        self.ear_buffer    = deque(maxlen=EAR_CONSEC_FRAMES)
        self.perclos_buf   = deque(maxlen=PERCLOS_WINDOW)
        self.consec_closed = 0
        self.blink_count   = 0
        self.frames_drowsy = 0
        self.alert_level   = "NORMAL"
        self._in_blink     = False

        # Try dlib first
        self.use_dlib = False
        if DLIB_AVAILABLE and IMUTILS_AVAILABLE:
            self.detector = dlib.get_frontal_face_detector()
            pred_path = shape_predictor_path or os.path.join(
                os.path.dirname(__file__), '..', 'model',
                'shape_predictor_68_face_landmarks.dat'
            )
            if os.path.exists(pred_path):
                self.predictor = dlib.shape_predictor(pred_path)
                self.use_dlib  = True
                print("[INFO] Using dlib 68-point landmark detector")

        # Fallback: OpenCV Haar cascade
        if not self.use_dlib:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            eye_cascade_path  = cv2.data.haarcascades + 'haarcascade_eye.xml'
            self.eye_cascade  = cv2.CascadeClassifier(eye_cascade_path)
            print("[INFO] dlib not available or model file missing — using OpenCV Haar cascade fallback")

    def reset(self):
        self.ear_buffer.clear()
        self.perclos_buf.clear()
        self.consec_closed = 0
        self.blink_count   = 0
        self.frames_drowsy = 0
        self.alert_level   = "NORMAL"
        self._in_blink     = False

    # ── Main processing entry point ───────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> dict:
        if self.use_dlib:
            return self._process_dlib(frame)
        else:
            return self._process_haar(frame)

    # ── dlib pipeline ─────────────────────────────────────────────────────────
    def _process_dlib(self, frame: np.ndarray) -> dict:
        import os
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)

        ear, pitch, yaw = 0.0, 0.0, 0.0
        face_detected   = False

        for rect in rects:
            face_detected = True
            shape = face_utils.shape_to_np(self.predictor(gray, rect))

            left_eye  = shape[LEFT_EYE_IDX]
            right_eye = shape[RIGHT_EYE_IDX]
            ear       = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            pitch, yaw = get_head_pose(shape, frame.shape)

            # Draw landmarks
            self._draw_eye_contour(frame, left_eye)
            self._draw_eye_contour(frame, right_eye)

            # Draw face bounding box
            x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
            cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 200, 100), 1)
            break  # process only the first (closest) face

        return self._compute_alert(frame, ear, pitch, yaw, face_detected)

    # ── Haar cascade fallback ─────────────────────────────────────────────────
    def _process_haar(self, frame: np.ndarray) -> dict:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        ear, pitch, yaw = 0.0, 0.0, 0.0
        face_detected   = False

        for (fx, fy, fw, fh) in faces[:1]:
            face_detected = True
            face_gray = gray[fy:fy+fh, fx:fx+fw]
            face_col  = frame[fy:fy+fh, fx:fx+fw]
            cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (100, 200, 100), 1)

            eyes = self.eye_cascade.detectMultiScale(
                face_gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
            )
            eye_areas = []
            for (ex, ey, ew, eh) in eyes[:2]:
                eye_areas.append(ew * eh)
                cv2.rectangle(face_col, (ex, ey), (ex+ew, ey+eh), (0, 255, 255), 1)

            # Estimate EAR from eye bounding box aspect ratio
            # Typical open eye h/w ≈ 0.3–0.4; closed ≈ 0.1–0.15
            if len(eyes) >= 2:
                avg_ratio = np.mean([eh / max(ew, 1) for (ex, ey, ew, eh) in eyes[:2]])
                ear = float(np.clip(avg_ratio * 0.7, 0, 0.45))
            elif len(eyes) == 1:
                ex, ey, ew, eh = eyes[0]
                ear = float(np.clip((eh / max(ew, 1)) * 0.7, 0, 0.45))
            else:
                ear = 0.15  # no eyes found → likely closed

        return self._compute_alert(frame, ear, pitch, yaw, face_detected)

    # ── Alert logic ───────────────────────────────────────────────────────────
    def _compute_alert(self, frame, ear, pitch, yaw, face_detected):
        eye_closed = (ear < EAR_THRESHOLD) if face_detected else False

        # Blink counter
        if eye_closed and not self._in_blink:
            self._in_blink = True
        elif not eye_closed and self._in_blink:
            self._in_blink  = False
            self.blink_count += 1

        # Consecutive closed frames
        if eye_closed:
            self.consec_closed += 1
        else:
            self.consec_closed = 0

        # PERCLOS
        self.perclos_buf.append(1 if eye_closed else 0)
        perclos = np.mean(self.perclos_buf) if self.perclos_buf else 0.0

        # Head pose flags
        head_nod      = abs(pitch) > HEAD_PITCH_THRESHOLD
        head_distract = abs(yaw)   > HEAD_YAW_THRESHOLD

        # Alert level
        drowsy = False
        if perclos >= PERCLOS_THRESHOLD or self.consec_closed >= EAR_CONSEC_FRAMES:
            self.alert_level   = "DANGER"
            drowsy             = True
            self.frames_drowsy += 1
        elif self.consec_closed >= EAR_CONSEC_FRAMES // 2 or head_nod:
            self.alert_level = "WARNING"
        else:
            self.alert_level = "NORMAL"

        annotated = self._draw_hud(
            frame, ear, pitch, yaw, perclos,
            self.alert_level, face_detected, head_nod, head_distract
        )

        return {
            "frame":        annotated,
            "ear":          ear,
            "pitch":        pitch,
            "yaw":          yaw,
            "perclos":      round(perclos, 3),
            "blink_count":  self.blink_count,
            "frames_drowsy":self.frames_drowsy,
            "drowsy":       drowsy,
            "alert_level":  self.alert_level,
            "face_detected":face_detected,
        }

    # ── Drawing helpers ───────────────────────────────────────────────────────
    def _draw_eye_contour(self, frame, eye_pts):
        hull = cv2.convexHull(eye_pts)
        cv2.drawContours(frame, [hull], -1, (0, 255, 255), 1)

    def _draw_hud(self, frame, ear, pitch, yaw, perclos,
                  alert_level, face_detected, head_nod, head_distract):
        h, w = frame.shape[:2]

        # Alert banner
        colors = {"NORMAL": (34, 180, 34), "WARNING": (0, 165, 255), "DANGER": (0, 0, 220)}
        color  = colors.get(alert_level, (255, 255, 255))

        # Semi-transparent overlay for HUD panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, 160), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # HUD text
        def put(text, y, col=(220, 220, 220), scale=0.52, thick=1):
            cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, col, thick, cv2.LINE_AA)

        put("DRIVER ALERT SYSTEM", 20, (200, 200, 200), 0.48)
        put(f"EAR    : {ear:.3f}",   44,
            (0, 80, 255) if ear < EAR_THRESHOLD else (180, 255, 180))
        put(f"Pitch  : {pitch:+.1f}°", 66,
            (0, 165, 255) if abs(pitch) > HEAD_PITCH_THRESHOLD else (220, 220, 220))
        put(f"Yaw    : {yaw:+.1f}°",   88,
            (0, 165, 255) if abs(yaw) > HEAD_YAW_THRESHOLD else (220, 220, 220))
        put(f"PERCLOS: {perclos*100:.1f}%", 110,
            (0, 80, 255) if perclos >= PERCLOS_THRESHOLD else (220, 220, 220))
        put(f"Blinks : {self.blink_count}", 132, (220, 220, 220))

        # Status badge (top right)
        label = f"  {alert_level}  "
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        bx = w - tw - 16
        cv2.rectangle(frame, (bx - 4, 8), (bx + tw + 4, 8 + th + 10), color, -1)
        cv2.putText(frame, label, (bx, 8 + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # Warning messages
        msg_y = h - 20
        if not face_detected:
            cv2.putText(frame, "NO FACE DETECTED", (w//2 - 100, msg_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 2, cv2.LINE_AA)
        elif alert_level == "DANGER":
            # Flashing red border
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 220), 4)
            cv2.putText(frame, "⚠  DROWSINESS DETECTED — PULL OVER!", (30, msg_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 220), 2, cv2.LINE_AA)
        elif alert_level == "WARNING":
            cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 165, 255), 3)
            if head_nod:
                cv2.putText(frame, "HEAD NOD DETECTED", (w//2 - 100, msg_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, "EYES CLOSING — STAY ALERT", (w//2 - 120, msg_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)

        if head_distract and alert_level == "NORMAL":
            cv2.putText(frame, "EYES ON ROAD", (w//2 - 70, msg_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2, cv2.LINE_AA)

        return frame
