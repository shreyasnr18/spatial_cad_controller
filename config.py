import os
import pyautogui

# --- Camera & System Settings ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MAX_HANDS = 2

# Screen resolution detection
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Workspace Active ROI Margins
MARGIN_X = 80
MARGIN_Y = 60

# --- Heavy Anti-Jitter Spatial Filter Settings ---
HAND_ONE_EURO_MIN_CUTOFF = 0.001   # Heavy smoothing for static hand hold
HAND_ONE_EURO_BETA = 0.015         # Dynamic responsiveness during quick movements

# --- 3D CAD Grid Snapping & Deadzone Thresholds ---
MIN_DRAW_DISTANCE_MM = 20.0       # Ignore hand movements smaller than 20mm
GRID_SNAP_SIZE_MM = 10.0          # Snap points to nearest 10mm spatial grid for clean geometry

# --- Kinematic Gesture Thresholds ---
PINCH_ENTER_3D = 0.038
PINCH_EXIT_3D = 0.055
RIGHT_CLICK_PINCH_3D = 0.045
FIST_THRESHOLD_3D = 0.080

# --- Multi-Directional Scroll Sensitivity ---
SCROLL_SENSITIVITY_V = 10
SCROLL_SENSITIVITY_H = 8

# --- State Identifiers ---
STATE_FREE_HOVER = "FREE_HOVER"
STATE_LH_CLICK_DRAG = "LH_LEFT_CLICK"
STATE_LH_RIGHT_CLICK = "LH_RIGHT_CLICK"
STATE_RH_MULTI_SCROLL = "RH_2D_MULTI_SCROLL"
STATE_RH_ORBIT = "RH_3D_ORBIT"
STATE_SYSTEM_PAUSED = "SYSTEM_PAUSED"

# --- Advanced Face Sculpting Definitions ---
# Monocular depth estimation model ("MiDaS_small" for fast CPU, "DPT_Large" or "DPT_Hybrid" for GPU)
DEPTH_ENGINE_MODEL = "MiDaS_small"

# Face ROI Expansion (0.15 = 15% extra margin around face bounding box for clean cropping)
FACE_ROI_MARGIN = 0.15

# Color schemes for solid face sculpt shading (BGR format)
SCULPT_COLOR_BASE = (200, 200, 200)    # Base Material Color (Light Grey)
SCULPT_COLOR_DETAIL = (40, 160, 220)   # Eye/Lip Contour Detail Color (Golden Yellow)