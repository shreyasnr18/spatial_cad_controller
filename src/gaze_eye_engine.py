import cv2
import math
import os
import time
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import config
from src.one_euro_filter import OneEuroFilter2D

FACE_MODEL_PATH = "face_landmarker.task"
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


class OcularGazeEngine:
    """Sub-millimeter Iris Tracking and Dual-Eyelid EAR Blink State Machine Engine using MediaPipe Tasks."""

    def __init__(self):
        # Automatically download Face Landmarker model asset if missing locally
        if not os.path.exists(FACE_MODEL_PATH):
            print("[Gaze Engine] Downloading MediaPipe Face Landmarker model asset (~4MB)...")
            urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
            print("[Gaze Engine] Model asset ready.")

        base_options = python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.70,
            min_tracking_confidence=0.70,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # 1 Euro Filter for zero-jitter eyeball tracking
        self.gaze_filter = OneEuroFilter2D(
            config.GAZE_ONE_EURO_MIN_CUTOFF, config.GAZE_ONE_EURO_BETA
        )

        # Blink State Machine variables
        self.blink_start_time = 0.0
        self.last_blink_release_time = 0.0
        self.is_eye_closed = False
        self.blink_count = 0

    def _euclidean_dist(self, p1, p2) -> float:
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

    def calculate_ear(self, landmarks) -> float:
        """Calculates Eye Aspect Ratio (EAR) across left and right eyelids."""
        # Left Eye Landmarks
        l_top1, l_bot1 = landmarks[160], landmarks[144]
        l_top2, l_bot2 = landmarks[158], landmarks[153]
        l_left, l_right = landmarks[33], landmarks[133]

        left_ear = (
            self._euclidean_dist(l_top1, l_bot1)
            + self._euclidean_dist(l_top2, l_bot2)
        ) / (2.0 * self._euclidean_dist(l_left, l_right) + 1e-6)

        # Right Eye Landmarks
        r_top1, r_bot1 = landmarks[385], landmarks[380]
        r_top2, r_bot2 = landmarks[387], landmarks[373]
        r_left, r_right = landmarks[362], landmarks[263]

        right_ear = (
            self._euclidean_dist(r_top1, r_bot1)
            + self._euclidean_dist(r_top2, r_bot2)
        ) / (2.0 * self._euclidean_dist(r_left, r_right) + 1e-6)

        return (left_ear + right_ear) / 2.0

    def process_frame(self, frame, timestamp_sec: float):
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int(timestamp_sec * 1000)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        gaze_pos = None
        blink_event = None  # None, "SINGLE_BLINK", or "DOUBLE_BLINK"

        if detection_result.face_landmarks:
            lm = detection_result.face_landmarks[0]

            # Extract Iris Centroids (468 = Left Iris Center, 473 = Right Iris Center)
            if len(lm) >= 474:
                l_iris, r_iris = lm[468], lm[473]

                # Horizontal Ocular Drift Ratio
                l_ratio_x = (l_iris.x - lm[33].x) / (lm[133].x - lm[33].x + 1e-6)
                r_ratio_x = (r_iris.x - lm[362].x) / (lm[263].x - lm[362].x + 1e-6)
                avg_ratio_x = (l_ratio_x + r_ratio_x) / 2.0

                # Vertical Ocular Drift Ratio
                l_ratio_y = (l_iris.y - lm[159].y) / (lm[145].y - lm[159].y + 1e-6)
                r_ratio_y = (r_iris.y - lm[386].y) / (lm[374].y - lm[386].y + 1e-6)
                avg_ratio_y = (l_ratio_y + r_ratio_y) / 2.0

                # Map Normalized Gaze Ratio to Screen Coordinates
                norm_x = np.clip(
                    (avg_ratio_x - config.GAZE_X_MIN)
                    / (config.GAZE_X_MAX - config.GAZE_X_MIN),
                    0.0,
                    1.0,
                )
                norm_y = np.clip(
                    (avg_ratio_y - config.GAZE_Y_MIN)
                    / (config.GAZE_Y_MAX - config.GAZE_Y_MIN),
                    0.0,
                    1.0,
                )

                raw_gaze_x = norm_x * config.SCREEN_WIDTH
                raw_gaze_y = norm_y * config.SCREEN_HEIGHT

                # Filter coordinates using 1 Euro Filter
                smooth_x, smooth_y = self.gaze_filter.filter(
                    raw_gaze_x, raw_gaze_y, timestamp_sec
                )
                gaze_pos = (int(smooth_x), int(smooth_y))

                # Visual Feedback on Eye Landmarks
                cv2.circle(
                    frame,
                    (int(l_iris.x * w), int(l_iris.y * h)),
                    3,
                    (0, 255, 255),
                    -1,
                )
                cv2.circle(
                    frame,
                    (int(r_iris.x * w), int(r_iris.y * h)),
                    3,
                    (0, 255, 255),
                    -1,
                )

            # --- BLINK DETECTION STATE MACHINE ---
            ear = self.calculate_ear(lm)
            current_ms = time.time() * 1000.0

            if ear < config.EAR_BLINK_THRESHOLD:
                if not self.is_eye_closed:
                    self.is_eye_closed = True
                    self.blink_start_time = current_ms
            else:
                if self.is_eye_closed:
                    self.is_eye_closed = False
                    blink_duration = current_ms - self.blink_start_time

                    if blink_duration >= config.SINGLE_BLINK_MIN_MS:
                        if (
                            current_ms - self.last_blink_release_time
                            < config.DOUBLE_BLINK_WINDOW_MS
                        ):
                            self.blink_count += 1
                        else:
                            self.blink_count = 1
                        self.last_blink_release_time = current_ms

            # Evaluate Blink Event Window
            if (
                self.blink_count == 1
                and (current_ms - self.last_blink_release_time)
                > config.DOUBLE_BLINK_WINDOW_MS
            ):
                blink_event = "SINGLE_BLINK"
                self.blink_count = 0
            elif self.blink_count >= 2:
                blink_event = "DOUBLE_BLINK"
                self.blink_count = 0

        return frame, gaze_pos, blink_event