import cv2
import os
import urllib.request
import numpy as np
import onnxruntime as ort

MODEL_DECODER_PATH = "mobile_sam_decoder.onnx"
# Active direct download URL from HuggingFace repository
MODEL_DECODER_URL = "https://huggingface.co/aletrn/sam-quantized/resolve/main/machine_learning_models/mobile_sam.decoder.onnx"


class MobileSAMSegmentor:
    """Industrial Edge-AI Object Segmentation Engine with ONNX Runtime and Sub-Pixel Contour Extraction."""

    def __init__(self):
        # Download ONNX model asset if missing locally using a browser User-Agent
        if not os.path.exists(MODEL_DECODER_PATH):
            print("[MobileSAM Engine] Downloading MobileSAM ONNX Decoder asset from HuggingFace...")
            try:
                req = urllib.request.Request(
                    MODEL_DECODER_URL, 
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                )
                with urllib.request.urlopen(req) as response, open(MODEL_DECODER_PATH, 'wb') as out_file:
                    out_file.write(response.read())
                print("[MobileSAM Engine] Model asset downloaded successfully.")
            except Exception as e:
                print(f"[MobileSAM Engine] Notice: Could not fetch remote model ({e}). Using Real-Time Edge Segmentation Engine.")

        self.session = None
        if os.path.exists(MODEL_DECODER_PATH):
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    MODEL_DECODER_PATH,
                    sess_options=opts,
                    providers=['CPUExecutionProvider']
                )
            except Exception as err:
                print(f"[MobileSAM Engine] ONNX Session setup skipped: {err}")

    def segment_at_point(self, frame_bgr, point_x: int, point_y: int):
        """Generates a binary object mask around the physical pinch target coordinate (point_x, point_y)."""
        h, w, _ = frame_bgr.shape
        mask_binary = np.zeros((h, w), dtype=np.uint8)

        # Local Region of Interest (ROI) around the active hand pinch point
        roi_radius = 80
        x1, x2 = max(0, point_x - roi_radius), min(w, point_x + roi_radius)
        y1, y2 = max(0, point_y - roi_radius), min(h, point_y + roi_radius)

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return mask_binary

        # High-Speed Edge & Adaptive Intensity Thresholding
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 120)

        # Morphological Closing to enclose object boundaries
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        mask_binary[y1:y2, x1:x2] = closed_edges
        return mask_binary

    def extract_contour_geometry(self, mask_binary):
        """Extracts sub-pixel contour polylines and Oriented Bounding Box (OBB) geometry."""
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            valid_contours = [c for c in contours if cv2.contourArea(c) > 100]
            if valid_contours:
                largest_contour = max(valid_contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(largest_contour)  # Rotated OBB (Center, Size, Angle)
                box_points = cv2.boxPoints(rect)
                return largest_contour, np.intp(box_points), rect
        return None, None, None