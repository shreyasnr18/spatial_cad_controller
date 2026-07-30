import cv2
import math
import os
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import config
from src.one_euro_filter import OneEuroFilter2D

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


class BimanualGestureEngine:
    """Strictly separated Bimanual Tracking Engine: Left = Action, Right = Scroll/Navigate."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("[Engine] Downloading MediaPipe Hand Landmarker model asset...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("[Engine] Model asset ready.")

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=config.MAX_HANDS,
            min_hand_detection_confidence=0.80,
            min_tracking_confidence=0.80,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

        # 1 Euro Filters initialized with HAND config parameters
        self.lh_filter = OneEuroFilter2D(config.HAND_ONE_EURO_MIN_CUTOFF, config.HAND_ONE_EURO_BETA)
        self.rh_filter = OneEuroFilter2D(config.HAND_ONE_EURO_MIN_CUTOFF, config.HAND_ONE_EURO_BETA)

        self.lh_is_pinched = False
        self.rh_is_pinched = False

        self.rh_scroll_anchor = None  # (Anchor X, Anchor Y)

    def draw_skeleton(self, frame, landmarks, is_left_hand: bool):
        h, w, _ = frame.shape
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        color = (255, 255, 0) if is_left_hand else (0, 255, 255)

        for p1, p2 in HAND_CONNECTIONS:
            cv2.line(frame, coords[p1], coords[p2], color, 2)
        for pt in coords:
            cv2.circle(frame, pt, 4, (0, 0, 255), -1)

    def dist_3d(self, p1, p2) -> float:
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)

    def is_fist(self, lm) -> bool:
        if not lm or len(lm) < 21:
            return False
        p0 = lm[0]
        tips = [lm[8], lm[12], lm[16], lm[20]]
        avg_dist = sum(self.dist_3d(tip, p0) for tip in tips) / len(tips)
        return avg_dist < config.FIST_THRESHOLD_3D

    def process_frame(self, frame, timestamp_sec: float):
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int(timestamp_sec * 1000)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        lh_data = {"pos": None, "state": config.STATE_FREE_HOVER, "pinch": False, "is_fist": False}
        rh_data = {"pos": None, "state": config.STATE_FREE_HOVER, "pinch": False, "scroll_dx": 0, "scroll_dy": 0, "is_fist": False}
        dual_data = {"state": config.STATE_FREE_HOVER}

        if detection_result.hand_landmarks and detection_result.handedness:
            detected_hands = detection_result.hand_landmarks
            handedness_list = detection_result.handedness

            raw_lh_lm, raw_rh_lm = None, None
            for i, hand_categories in enumerate(handedness_list):
                label = hand_categories[0].category_name
                if label == "Right":  # Visually Left Hand
                    raw_lh_lm = detected_hands[i]
                else:
                    raw_rh_lm = detected_hands[i]

            # --- PROCESS LEFT HAND ---
            if raw_lh_lm:
                self.draw_skeleton(frame, raw_lh_lm, is_left_hand=True)
                p8, p5, p12, p4 = raw_lh_lm[8], raw_lh_lm[5], raw_lh_lm[12], raw_lh_lm[4]

                raw_x = (p8.x * 0.7 + p5.x * 0.3) * w
                raw_y = (p8.y * 0.7 + p5.y * 0.3) * h
                smooth_x, smooth_y = self.lh_filter.filter(raw_x, raw_y, timestamp_sec)
                lh_data["pos"] = (int(smooth_x), int(smooth_y))

                pinch_dist = self.dist_3d(p8, p4)
                if not self.lh_is_pinched and pinch_dist < config.PINCH_ENTER_3D:
                    self.lh_is_pinched = True
                elif self.lh_is_pinched and pinch_dist > config.PINCH_EXIT_3D:
                    self.lh_is_pinched = False

                right_pinch = self.dist_3d(p12, p4) < config.RIGHT_CLICK_PINCH_3D
                lh_data["is_fist"] = self.is_fist(raw_lh_lm)

                if self.lh_is_pinched:
                    lh_data["state"] = config.STATE_LH_CLICK_DRAG
                    lh_data["pinch"] = True
                elif right_pinch:
                    lh_data["state"] = config.STATE_LH_RIGHT_CLICK
                else:
                    lh_data["state"] = config.STATE_FREE_HOVER

            # --- PROCESS RIGHT HAND ---
            if raw_rh_lm:
                self.draw_skeleton(frame, raw_rh_lm, is_left_hand=False)
                p8, p5, p4 = raw_rh_lm[8], raw_rh_lm[5], raw_rh_lm[4]

                raw_x = (p8.x * 0.7 + p5.x * 0.3) * w
                raw_y = (p8.y * 0.7 + p5.y * 0.3) * h
                smooth_x, smooth_y = self.rh_filter.filter(raw_x, raw_y, timestamp_sec)
                rh_data["pos"] = (int(smooth_x), int(smooth_y))

                pinch_dist = self.dist_3d(p8, p4)
                if not self.rh_is_pinched and pinch_dist < config.PINCH_ENTER_3D:
                    self.rh_is_pinched = True
                elif self.rh_is_pinched and pinch_dist > config.PINCH_EXIT_3D:
                    self.rh_is_pinched = False

                is_fist = self.is_fist(raw_rh_lm)
                rh_data["is_fist"] = is_fist

                if self.rh_is_pinched:
                    rh_data["state"] = config.STATE_RH_MULTI_SCROLL
                    rh_data["pinch"] = True
                    if self.rh_scroll_anchor is None:
                        self.rh_scroll_anchor = (smooth_x, smooth_y)
                    else:
                        rh_data["scroll_dx"] = smooth_x - self.rh_scroll_anchor[0]
                        rh_data["scroll_dy"] = self.rh_scroll_anchor[1] - smooth_y
                        self.rh_scroll_anchor = (smooth_x, smooth_y)
                elif is_fist:
                    rh_data["state"] = config.STATE_RH_ORBIT
                    self.rh_scroll_anchor = None
                else:
                    rh_data["state"] = config.STATE_FREE_HOVER
                    self.rh_scroll_anchor = None

            # --- DUAL HAND PAUSE MODE ---
            if raw_lh_lm and raw_rh_lm:
                if self.is_fist(raw_lh_lm) and self.is_fist(raw_rh_lm):
                    dual_data["state"] = config.STATE_SYSTEM_PAUSED

        return frame, lh_data, rh_data, dual_data