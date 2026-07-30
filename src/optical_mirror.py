import cv2
import numpy as np


class OpticalProjectionEngine:
    """Handles optical inversion, brightness/contrast compensation, and homography alignment for 45-degree beam splitters."""

    def __init__(self, enable_optical_mode: bool = False, flip_code: int = 1):
        # enable_optical_mode defaults to False so normal display testing stays right-side up
        # flip_code: 1 = Horizontal mirror (selfie mode), 0 = Vertical flip (45° glass), -1 = Both
        self.enable_optical_mode = enable_optical_mode
        self.flip_code = flip_code
        self.homography_matrix = None

    def apply_mirror_transform(self, frame):
        """Flips display output to compensate for 45-degree glass reflection or standard selfie view."""
        if not self.enable_optical_mode:
            return frame

        # Apply user-configured flip transformation
        mirrored = cv2.flip(frame, self.flip_code)

        # Enhance contrast/brightness for high transparency glass
        enhanced = cv2.convertScaleAbs(mirrored, alpha=1.25, beta=15)
        return enhanced

    def set_calibration_matrix(self, matrix: np.ndarray):
        """Sets the 3x3 homography transformation matrix from 4-point alignment."""
        self.homography_matrix = matrix

    def transform_point_to_optical_plane(self, x: float, y: float) -> tuple[int, int]:
        """Maps raw camera pixel coordinates directly to calibrated optical plane coordinates."""
        if self.homography_matrix is None:
            return int(x), int(y)

        pt = np.array([[[x, y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pt, self.homography_matrix)
        tx, ty = transformed[0][0]
        return int(tx), int(ty)