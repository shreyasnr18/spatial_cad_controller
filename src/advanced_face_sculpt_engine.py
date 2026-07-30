import os
import math
import numpy as np
import cv2
import torch
import config
from scipy.ndimage import gaussian_filter
from mediapipe.tasks.python import vision


class AdvancedFaceSculptEngine:
    """Industrial Real-Time Dense 3D Face Sculpt Reconstruction Engine with AI Depth Warping."""

    def __init__(self, use_gpu: bool = False):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        print(f"[Sculpt Engine] Initializing AI Depth Model on device: {self.device}...")

        model_type = config.DEPTH_ENGINE_MODEL
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if model_type == "MiDaS_small":
            self.transform = midas_transforms.small_transform
        else:
            self.transform = midas_transforms.dpt_transform

        self.FACE_CONNECTIONS_TESSELATION = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
        self.FACE_CONNECTIONS_CONTOURS = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS

        self.last_sculpt_vertices = None
        self.is_face_locked = False

    def process_advanced_depth_sculpt(self, frame_bgr, face_landmarks, face_bounding_box):
        """Processes RGB frame and MediaPipe landmarks, applying MiDaS depth warping for dense detailing."""
        h, w, _ = frame_bgr.shape
        self.is_face_locked = False

        if not face_landmarks or not face_bounding_box:
            return False

        self.is_face_locked = True

        xmin, ymin, fw, fh = face_bounding_box
        margin = config.FACE_ROI_MARGIN

        x_min_px = int(np.clip((xmin - margin) * w, 0, w))
        y_min_px = int(np.clip((ymin - margin) * h, 0, h))
        x_max_px = int(np.clip((xmin + fw + margin) * w, 0, w))
        y_max_px = int(np.clip((ymin + fh + margin) * h, 0, h))

        face_roi = frame_bgr[y_min_px:y_max_px, x_min_px:x_max_px]
        if face_roi.size == 0 or face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
            return False

        roi_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)

        img_input = self.transform(roi_rgb).to(self.device)

        with torch.no_grad():
            depth_map = self.model(img_input)
            depth_map = torch.nn.functional.interpolate(
                depth_map.unsqueeze(1),
                size=roi_rgb.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_numpy = depth_map.cpu().numpy()
        norm_depth = (depth_numpy - depth_numpy.min()) / (depth_numpy.max() - depth_numpy.min() + 1e-6)
        dense_smoothed_depth = gaussian_filter(norm_depth, sigma=1.5)

        pts_3d_sculpt = []
        for lm in face_landmarks:
            lm_px = int(lm.x * w)
            lm_py = int(lm.y * h)

            z_standard_mm = lm.z * w

            local_y = np.clip(lm_py - y_min_px, 0, dense_smoothed_depth.shape[0] - 1)
            local_x = np.clip(lm_px - x_min_px, 0, dense_smoothed_depth.shape[1] - 1)

            depth_warping_scalar = dense_smoothed_depth[local_y, local_x]
            z_warped = z_standard_mm + (depth_warping_scalar * 120.0)

            x_origin = (lm.x - 0.5) * w
            y_origin = -(lm.y - 0.5) * h
            pts_3d_sculpt.append([x_origin, y_origin, z_warped])

        self.last_sculpt_vertices = np.array(pts_3d_sculpt, dtype=np.float32)
        return True

    def render_solid_shaded_sculpt_viewport(self, canvas_w: int = 640, canvas_h: int = 480, rotation_deg: float = 0.0) -> np.ndarray:
        """Renders solid 3D face model with directional shading."""
        viewport = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        if not self.is_face_locked or self.last_sculpt_vertices is None:
            cv2.putText(viewport, "DENSE FACIAL SCULPT: WAITING FOR LOCK...", (20, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            return viewport

        center_x, center_y = canvas_w // 2, canvas_h // 2
        rad = np.radians(rotation_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        vertex_cache = []
        for vx, vy, vz in self.last_sculpt_vertices:
            rx = vx * cos_a + vz * sin_a
            ry = vy
            rz = -vx * sin_a + vz * cos_a

            scale = 1.3
            px = int(center_x + (rx + rz * 0.2) * scale)
            py = int(center_y - (ry + rz * 0.2) * scale)
            vertex_cache.append((px, py, rz))

        material_color = np.array(config.SCULPT_COLOR_BASE)

        for edge in self.FACE_CONNECTIONS_TESSELATION:
            p1_idx, p2_idx = edge.start, edge.end

            pt1_2d = (vertex_cache[p1_idx][0], vertex_cache[p1_idx][1])
            pt2_2d = (vertex_cache[p2_idx][0], vertex_cache[p2_idx][1])

            z1_warped = vertex_cache[p1_idx][2]
            z2_warped = vertex_cache[p2_idx][2]
            avg_z_sculpt = (z1_warped + z2_warped) / 2.0

            shading_factor = np.clip((avg_z_sculpt + 150) / 300, 0.45, 1.0)
            shaded_color = (material_color * shading_factor).astype(np.uint8)

            cv2.line(viewport, pt1_2d, pt2_2d, tuple(shaded_color.tolist()), 1, cv2.LINE_AA)

        contour_color = config.SCULPT_COLOR_DETAIL
        for edge in self.FACE_CONNECTIONS_CONTOURS:
            p1_idx, p2_idx = edge.start, edge.end

            pt1_2d = (vertex_cache[p1_idx][0], vertex_cache[p1_idx][1])
            pt2_2d = (vertex_cache[p2_idx][0], vertex_cache[p2_idx][1])

            cv2.line(viewport, pt1_2d, pt2_2d, contour_color, 1, cv2.LINE_AA)

        cv2.putText(viewport, "INDUSTRIAL FACIAL GEOMETRY SCULPT (AI DEPTH WARP)", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
        cv2.putText(viewport, f"DENSE SPATIAL VERTICES: {len(self.last_sculpt_vertices)}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        return viewport