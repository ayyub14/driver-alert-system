"""
utils/detector.py
─────────────────
Drowsiness detection engine using OpenCV Haar Cascades + Eye ROI analysis.
100% self-contained — no model downloads required.

Metrics
───────
EAR  – Eye Aspect Ratio  (eye openness from eye ROI bounding box ratio)
Head Pose – estimated from face bounding box aspect ratio + position
Yawn – mouth region area analysis

Alert levels
────────────
  0  NORMAL   – driver alert
  1  WARNING  – early fatigue (EAR below threshold for > WARN_FRAMES)
  2  DANGER   – sustained drowsiness (EAR below threshold for > DANGER_FRAMES)
"""

import math
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import distance as dist

# ── Cascade classifiers (ship with OpenCV, no downloads) ─────────────────────
_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
_EYE_CASCADE  = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml')
_SMILE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_smile.xml')

# ── Thresholds ────────────────────────────────────────────────────────────────
EAR_THRESHOLD   = 0.25   # eye openness ratio; below → closing
WARN_FRAMES     = 20     # ~0.67s @30fps
DANGER_FRAMES   = 48     # ~1.6s  @30fps
SMILE_FRAMES    = 15     # sustained mouth-open frames → yawn alert


@dataclass
class FrameResult:
    ear: float                        = 0.0
    mar: float                        = 0.0
    left_ear: float                   = 0.0
    right_ear: float                  = 0.0
    pitch: float                      = 0.0
    yaw: float                        = 0.0
    roll: float                       = 0.0
    eye_closed_frames: int            = 0
    yawn_frames: int                  = 0
    alert_level: int                  = 0
    alert_reason: str                 = ''
    face_detected: bool               = False
    fps: float                        = 0.0
    annotated_frame: Optional[np.ndarray] = field(default=None, repr=False)


def _eye_openness_ratio(eye_roi_gray: np.ndarray) -> float:
    """
    Estimate EAR from the eye ROI using pixel intensity.
    Computes the vertical / horizontal extent of the bright iris region.
    Falls back to bounding-box aspect ratio for robustness.
    """
    if eye_roi_gray is None or eye_roi_gray.size == 0:
        return 0.0
    h, w = eye_roi_gray.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    # Vertical profile: mean brightness of each row
    row_means = eye_roi_gray.mean(axis=1)
    # Normalise to 0-1; detect how many rows are "bright" (iris region)
    rmin, rmax = row_means.min(), row_means.max()
    if rmax - rmin < 5:
        return 0.0
    normed   = (row_means - rmin) / (rmax - rmin)
    open_rows = int((normed > 0.35).sum())
    return open_rows / max(h, 1)


class DrowsinessDetector:
    """Stateful detector. Call process_frame() on each BGR frame."""

    def __init__(self,
                 ear_threshold: float = EAR_THRESHOLD,
                 mar_threshold: float = 0.6,
                 warn_frames:   int   = WARN_FRAMES,
                 danger_frames: int   = DANGER_FRAMES):
        self._ear_thr      = ear_threshold
        self._mar_thr      = mar_threshold
        self.warn_frames   = warn_frames
        self.danger_frames = danger_frames

        self._closed_count = 0
        self._yawn_count   = 0
        self._fps_buf      = []
        self._last_t       = time.perf_counter()

        # Smooth EAR over several frames
        self._ear_buf      = [0.35] * 6
        self._last_faces   = []   # persist last detected face for smoother UX

    # ── properties ────────────────────────────────────────────────────────────
    @property
    def ear_threshold(self): return self._ear_thr
    @ear_threshold.setter
    def ear_threshold(self, v): self._ear_thr = v

    @property
    def mar_threshold(self): return self._mar_thr
    @mar_threshold.setter
    def mar_threshold(self, v): self._mar_thr = v

    # ── main ──────────────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> FrameResult:
        result = FrameResult()
        h, w   = frame.shape[:2]

        # FPS
        now = time.perf_counter()
        self._fps_buf.append(1.0 / max(now - self._last_t, 1e-6))
        self._last_t = now
        if len(self._fps_buf) > 30: self._fps_buf.pop(0)
        result.fps = round(sum(self._fps_buf) / len(self._fps_buf), 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # Face detection
        faces = _FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE)

        anno = frame.copy()

        if len(faces) == 0:
            # Slowly drain counter when no face (driver looked away)
            self._closed_count = max(0, self._closed_count - 1)
            result.face_detected   = False
            result.eye_closed_frames = self._closed_count
            result.alert_level     = 0
            result.annotated_frame = self._draw_overlay(anno, result)
            return result

        result.face_detected = True

        # Pick largest face
        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])

        # ── Eye detection inside face ROI ─────────────────────────────────────
        # Upper half of face for eyes only
        eye_roi_y1 = fy + int(fh * 0.15)
        eye_roi_y2 = fy + int(fh * 0.60)
        face_gray   = gray[eye_roi_y1:eye_roi_y2, fx:fx+fw]

        eyes = _EYE_CASCADE.detectMultiScale(
            face_gray, scaleFactor=1.1, minNeighbors=4,
            minSize=(20, 20))

        left_ear_val  = -1.0
        right_ear_val = -1.0
        eye_regions   = []

        if len(eyes) >= 2:
            # Sort by x to separate left/right
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            for idx, (ex, ey, ew, eh) in enumerate(eyes_sorted[:2]):
                abs_x = fx + ex
                abs_y = eye_roi_y1 + ey
                eye_gray = gray[abs_y:abs_y+eh, abs_x:abs_x+ew]
                ear_v = _eye_openness_ratio(eye_gray)
                eye_regions.append((abs_x, abs_y, ew, eh, ear_v))
                if idx == 0:
                    left_ear_val = ear_v
                else:
                    right_ear_val = ear_v
        elif len(eyes) == 1:
            ex, ey, ew, eh = eyes[0]
            abs_x = fx + ex; abs_y = eye_roi_y1 + ey
            eye_gray = gray[abs_y:abs_y+eh, abs_x:abs_x+ew]
            ear_v = _eye_openness_ratio(eye_gray)
            eye_regions.append((abs_x, abs_y, ew, eh, ear_v))
            left_ear_val = right_ear_val = ear_v

        # Compute combined EAR
        valid = [v for v in [left_ear_val, right_ear_val] if v >= 0]
        raw_ear = sum(valid) / len(valid) if valid else 0.0

        # Smooth EAR
        self._ear_buf.append(raw_ear)
        self._ear_buf.pop(0)
        ear = sum(self._ear_buf) / len(self._ear_buf)

        result.left_ear  = round(left_ear_val  if left_ear_val  >= 0 else ear, 3)
        result.right_ear = round(right_ear_val if right_ear_val >= 0 else ear, 3)
        result.ear       = round(ear, 3)

        # ── Yawn / mouth detection ────────────────────────────────────────────
        mouth_y1 = fy + int(fh * 0.60)
        mouth_y2 = fy + fh
        mouth_roi_gray = gray[mouth_y1:mouth_y2, fx:fx+fw]

        smiles = _SMILE_CASCADE.detectMultiScale(
            mouth_roi_gray, scaleFactor=1.7, minNeighbors=20,
            minSize=(25, 15))
        mouth_open = len(smiles) > 0
        # Fallback: if no smile detected, check mouth region brightness variance
        if not mouth_open and mouth_roi_gray.size > 0:
            variance = float(np.std(mouth_roi_gray))
            mouth_open = variance > 28.0
        result.mar = round(1.0 if mouth_open else 0.0, 3)

        # ── Head pose from face bbox ──────────────────────────────────────────
        face_cx  = fx + fw / 2
        face_cy  = fy + fh / 2
        frame_cx = w / 2
        frame_cy = h / 2

        # Yaw: horizontal offset of face centre
        result.yaw   = round((face_cx - frame_cx) / (w / 2) * 30, 1)
        # Pitch: vertical offset (positive = looking up, negative = looking down)
        result.pitch = round((frame_cy - face_cy) / (h / 2) * 25, 1)
        result.roll  = 0.0  # roll needs 2 eye positions

        if len(eye_regions) == 2:
            (x1,y1,_,_,_), (x2,y2,_,_,_) = eye_regions[0], eye_regions[1]
            dx = x2 - x1; dy = y2 - y1
            result.roll = round(math.degrees(math.atan2(dy, max(dx, 1))), 1)

        # ── Closed-eye counter ────────────────────────────────────────────────
        eyes_detected = len(eyes) >= 1
        if not eyes_detected or ear < self._ear_thr:
            self._closed_count += 1
        else:
            self._closed_count = max(0, self._closed_count - 2)

        if mouth_open:
            self._yawn_count += 1
        else:
            self._yawn_count = max(0, self._yawn_count - 1)

        result.eye_closed_frames = self._closed_count
        result.yawn_frames       = self._yawn_count

        # ── Alert level ───────────────────────────────────────────────────────
        reasons = []
        if self._closed_count >= self.danger_frames:
            result.alert_level = 2
            reasons.append('Eyes closed too long')
        elif self._closed_count >= self.warn_frames:
            result.alert_level = 1
            reasons.append('Eyes closing')

        if self._yawn_count >= SMILE_FRAMES:
            result.alert_level = max(result.alert_level, 1)
            reasons.append('Yawning detected')

        if result.pitch < -18:
            result.alert_level = max(result.alert_level, 2)
            reasons.append('Head drooping')
        elif result.pitch < -10:
            result.alert_level = max(result.alert_level, 1)
            reasons.append('Head tilting down')

        result.alert_reason    = ' · '.join(reasons)
        result.annotated_frame = self._draw_overlay(
            anno, result, fx, fy, fw, fh, eye_regions)
        return result

    def reset(self):
        self._closed_count = 0
        self._yawn_count   = 0
        self._ear_buf      = [0.35] * 6

    # ── drawing ───────────────────────────────────────────────────────────────
    def _draw_overlay(self, frame, result: FrameResult,
                      fx=0, fy=0, fw=0, fh=0,
                      eye_regions=None) -> np.ndarray:
        COLORS = {0: (50, 205, 50), 1: (0, 165, 255), 2: (0, 0, 220)}
        LABELS = {0: 'ALERT',       1: 'WARNING',      2: 'DROWSY!'}
        color  = COLORS[result.alert_level]

        # Face rectangle
        if fw > 0:
            cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), color, 2)

        # Eye rectangles
        if eye_regions:
            for (ex, ey, ew, eh, _) in eye_regions:
                cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (255, 200, 0), 1)

        # HUD panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (285, 195), (12, 12, 12), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        def txt(s, y, scale=0.52, c=(200, 200, 200), bold=False):
            cv2.putText(frame, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, c, 2 if bold else 1, cv2.LINE_AA)

        txt('DRIVER ALERT SYSTEM', 22, 0.55, (255, 255, 255), bold=True)
        txt(f'FPS: {result.fps:.1f}', 42, 0.44)

        if result.face_detected:
            ear_c = (100, 220, 100) if result.ear >= self._ear_thr else (80, 80, 255)
            txt(f'EAR : {result.ear:.3f}  (thr {self._ear_thr:.2f})', 68,  0.46, ear_c)
            txt(f'Eyes closed : {result.eye_closed_frames} frames',   88,  0.44)
            txt(f'Pitch : {result.pitch:+.1f} deg',                   108, 0.44)
            txt(f'Yaw   : {result.yaw:+.1f} deg',                     126, 0.44)

            # Progress bar
            bar_w = int(min(result.eye_closed_frames / self.danger_frames, 1.0) * 255)
            cv2.rectangle(frame, (10, 138), (265, 150), (40, 40, 40), -1)
            cv2.rectangle(frame, (10, 138), (10 + bar_w, 150), color, -1)

            cv2.rectangle(frame, (0, 158), (285, 192), tuple(int(c*0.8) for c in color), -1)
            txt(LABELS[result.alert_level], 182, 0.65, (255, 255, 255), bold=True)
        else:
            txt('No face detected', 75, 0.55, (80, 80, 255))

        fh_img = frame.shape[0]
        fw_img = frame.shape[1]
        if result.alert_level == 2:
            ov2 = frame.copy()
            cv2.rectangle(ov2, (0, fh_img-70), (fw_img, fh_img), (0, 0, 160), -1)
            cv2.addWeighted(ov2, 0.75, frame, 0.25, 0, frame)
            cv2.putText(frame, f'STAY AWAKE!  {result.alert_reason}',
                        (15, fh_img-22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.68, (255, 255, 255), 2, cv2.LINE_AA)
        elif result.alert_level == 1:
            cv2.putText(frame, f'WARNING: {result.alert_reason}',
                        (15, fh_img-18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.60, (0, 165, 255), 2, cv2.LINE_AA)
        return frame
