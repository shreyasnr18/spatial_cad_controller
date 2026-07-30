import cv2
import os
import urllib.request
import numpy as np
import onnxruntime as ort

MODEL_PATH = "midas_small.onnx"
MODEL_URL = "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"


class ONNXDepthEstimator:
    """Industrial Edge-AI Depth Estimation Engine utilizing ONNX Runtime for CPU optimization."""

    def __init__(self):
        # Automatically fetch SOTA ONNX Depth Model weights if missing locally
        if not os.path.exists(MODEL_PATH):
            print("[ONNX Engine] Downloading MiDaS Small ONNX neural network asset (~60MB)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("[ONNX Engine] Model asset downloaded successfully.")

        # Initialize ONNX Runtime Session with CPU Execution Provider
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            MODEL_PATH, 
            sess_options=opts, 
            providers=['CPUExecutionProvider']
        )
        
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, frame_bgr):
        """Preprocesses camera frame into normalized 256x256 tensor for neural network input."""
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0

        # Normalize with ImageNet mean and std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std

        # Transpose from (H, W, C) to ONNX Tensor shape (1, C, H, W)
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0).astype(np.float32)
        return img

    def estimate_depth(self, frame_bgr):
        """Runs forward pass on ONNX Runtime model and extracts relative depth map."""
        tensor = self.preprocess(frame_bgr)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        depth_map = outputs[0][0]

        # Resize depth map back to camera frame resolution
        depth_resized = cv2.resize(depth_map, (frame_bgr.shape[1], frame_bgr.shape[0]))
        
        # Normalize depth map to 0 - 255 for spatial Z-axis coordinate lookup
        depth_norm = cv2.normalize(depth_resized, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return depth_norm

    def get_spatial_z(self, depth_map, pixel_x: int, pixel_y: int) -> float:
        """Extracts localized Z-axis depth scalar from specified (X, Y) pixel coordinate."""
        h, w = depth_map.shape
        x_clamped = int(np.clip(pixel_x, 0, w - 1))
        y_clamped = int(np.clip(pixel_y, 0, h - 1))
        
        # 3x3 local patch average to filter sensor noise
        patch = depth_map[max(0, y_clamped-1):min(h, y_clamped+2), max(0, x_clamped-1):min(w, x_clamped+2)]
        return float(np.mean(patch))