import math
import os
import urllib.request
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


class Face3DDigitalTwinEngine:
    """Real-Time 3D Face Mesh Reconstruction Engine."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("[Face Engine] Downloading MediaPipe Face Landmarker asset...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=vision.RunningMode.IMAGE
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        self.tesselation = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
        self.contours = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
        self.lips = vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
        self.left_eye = vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE
        self.right_eye = vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE

        self.last_3d_landmarks = None
        self.last_face_landmarks = None
        self.last_face_rect = None
        self.is_face_detected = False

    def process_frame(self, frame_bgr):
        """Extracts facial landmarks and calculates bounding box."""
        h, w, _ = frame_bgr.shape
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        detection_result = self.landmarker.detect(mp_image)

        if detection_result.face_landmarks:
            self.is_face_detected = True
            face_lm = detection_result.face_landmarks[0]
            self.last_face_landmarks = face_lm

            xs = [lm.x for lm in face_lm]
            ys = [lm.y for lm in face_lm]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            self.last_face_rect = [xmin, ymin, xmax - xmin, ymax - ymin]

            pts_3d = []
            for lm in face_lm:
                x = (lm.x - 0.5) * w
                y = -(lm.y - 0.5) * h
                z = lm.z * w
                pts_3d.append([x, y, z])

            self.last_3d_landmarks = np.array(pts_3d, dtype=np.float32)

            for conn in self.lips:
                p1, p2 = conn.start, conn.end
                pt1 = (int(face_lm[p1].x * w), int(face_lm[p1].y * h))
                pt2 = (int(face_lm[p2].x * w), int(face_lm[p2].y * h))
                cv2.line(frame_bgr, pt1, pt2, (0, 255, 255), 1)

            for conn in list(self.left_eye) + list(self.right_eye):
                p1, p2 = conn.start, conn.end
                pt1 = (int(face_lm[p1].x * w), int(face_lm[p1].y * h))
                pt2 = (int(face_lm[p2].x * w), int(face_lm[p2].y * h))
                cv2.line(frame_bgr, pt1, pt2, (255, 255, 0), 1)
        else:
            self.is_face_detected = False
            self.last_face_landmarks = None
            self.last_face_rect = None

        return frame_bgr

    def render_3d_face_viewport(self, canvas_w: int = 640, canvas_h: int = 480, rotation_deg: float = 0.0) -> np.ndarray:
        """Renders 3D face mesh viewport."""
        viewport = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        if not self.is_face_detected or self.last_3d_landmarks is None:
            cv2.putText(viewport, "3D FACE SCANNER: LOOK AT WEBCAM...", (20, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            return viewport

        center_x, center_y = canvas_w // 2, canvas_h // 2
        rad = np.radians(rotation_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        proj_2d = []
        for x, y, z in self.last_3d_landmarks:
            rx = x * cos_a + z * sin_a
            ry = y
            rz = -x * sin_a + z * cos_a

            px = int(center_x + rx * 1.2)
            py = int(center_y - ry * 1.2)
            proj_2d.append((px, py, rz))

        for conn in self.tesselation:
            p1_idx, p2_idx = conn.start, conn.end
            pt1 = proj_2d[p1_idx]
            pt2 = proj_2d[p2_idx]

            avg_z = (pt1[2] + pt2[2]) / 2.0
            depth_color = int(np.clip(180 + avg_z * 2.0, 60, 255))
            color = (depth_color, depth_color // 2, 0)

            cv2.line(viewport, (pt1[0], pt1[1]), (pt2[0], pt2[1]), color, 1, cv2.LINE_AA)

        for conn in self.contours:
            p1_idx, p2_idx = conn.start, conn.end
            pt1 = proj_2d[p1_idx]
            pt2 = proj_2d[p2_idx]
            cv2.line(viewport, (pt1[0], pt1[1]), (pt2[0], pt2[1]), (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(viewport, "REAL-TIME 3D DIGITAL TWIN FACE MODEL", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
        cv2.putText(viewport, f"SPATIAL LANDMARKS: {len(self.last_3d_landmarks)} (X, Y, Z)", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        return viewport