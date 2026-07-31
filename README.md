#  JARVIS Spatial CAD Controller & 3D Digital Twin (Phase 1)

>  **PROJECT STATUS: PHASE 1 COMPLETE**  
> This repository contains **Phase 1** of the JARVIS Spatial CAD Controller. **Phase 2** (featuring direct `.OBJ` CAD mesh exports, live skin texture projection, and full 3D engine integration) is currently under active development and will be released shortly!

---

##  Purpose of the Project

Traditional 3D CAD modeling and digital twin creation often require expensive dedicated depth sensors, complex software interfaces, and manual mouse/keyboard inputs. 

The **JARVIS Spatial CAD Controller** bridges physical interaction and 3D digital environments using standard, low-cost webcam hardware. The core objectives of Phase 1 are:
1. **Hands-Free Spatial Teleoperation:** Control 3D viewport rotation, zoom, and component disassembly using natural bimanual hand gestures.
2. **AI-Driven Hardware CAD Scanning:** Analyze physical objects (such as Arduino/PCB boards) held in front of the camera and reconstruct them as structured, exploded 3D CAD assemblies using Vision AI.
3. **Real-Time 3D Facial Digital Twin:** Extract high-density 3D spatial facial landmarks and combine them with neural monocular depth estimation to build an interactive, geometrically warped 3D facial sculpt mirroring the user's movements in real time.

---

## 📸 Real-Time 3D Facial Sculpting Showcase

The sculpting engine combines 478 MediaPipe 3D facial landmarks with AI depth warping to capture unique facial topography, nose structure, eye socket depth, and expressive mouth deformations at high FPS.

| Neutral Pose Lock | Expression & Open Mouth |
| :---: | :---: |
| <img src="assets/straight .png" width="400" alt="Straight Pose"> | <img src="assets/yawn face.png" width="400" alt="Yawn Face Pose"> |
| **Left Spatial Tilt** | **Right Spatial Tilt** |
| <img src="assets/left tilt.png" width="400" alt="Left Tilt Pose"> | <img src="assets/right tilt.png" width="400" alt="Right Tilt Pose"> |

---

##  Tech Stack & Libraries Used

The system is built entirely in **Python** using modern computer vision, deep learning, and spatial tracking libraries:

| Library | Purpose / Usage |
| :--- | :--- |
| **`opencv-python`** | Real-Time video processing, image manipulation, frame cropping, and 3D viewport rendering |
| **`mediapipe`** | Tasks API for extracting 3D spatial landmarks for hands (21 points) and faces (478 points) |
| **`torch` & `torchvision`** | PyTorch deep learning framework executing MiDaS neural monocular depth estimation |
| **`timm`** | PyTorch Image Models library providing EfficientNet backbones for depth models |
| **`groq`** | Ultra-low-latency API client for LLaMA 3.2 Vision multimodal object analysis |
| **`google-genai`** | Gemini 2.5 / 2.0 Flash multimodal vision API for secondary CAD parsing |
| **`python-dotenv`** | Secure management of API keys loaded from local `.env` files |
| **`pillow`** | Image encoding and PIL transformations for multimodal vision API payloads |
| **`scipy`** | Gaussian spatial filtering for smooth, noise-free depth map warping |
| **`pyautogui`** | OS-level input integration and screen resolution handling |
| **`numpy`** | Matrix math, 3D orthographic projections, and vector translations |

---

##  Encountered Errors & Technical Solutions

During Phase 1 development, several key technical roadblocks were encountered and resolved:

### 1. Classical Edge Detection Erased Target Objects
* **Issue:** Initial attempts to isolate held objects (e.g., Arduino boards) using Canny edge detection and hand-masking applied a black circle over hands, which unintentionally erased the target object itself.
* **Fix:** Replaced classical pixel thresholding with an asynchronous **Multimodal Vision Engine** (Groq LLaMA 3.2 Vision & Gemini Flash). The AI identifies the object directly from the camera snapshot and returns a structured JSON 3D assembly tree.

### 2. Keyboard Event Latency in OpenCV
* **Issue:** Triggering AI scans via `SPACEBAR` failed if the active OS window focus was inside VS Code rather than the OpenCV window.
* **Fix:** Added a **hands-free gesture auto-trigger**. Holding a 0.5-second pinch gesture over an object automatically fires the background AI vision thread without touching the keyboard.

### 3. MediaPipe Legacy Import Breakdown
* **Issue:** Newer MediaPipe builds threw `AttributeError: module 'mediapipe' has no attribute 'solutions'` or failed on missing `mediapipe.python` paths.
* **Fix:** Migrated the perception pipeline to the modern **MediaPipe Tasks API** (`mediapipe.tasks.python.vision.FaceLandmarker`), incorporating automatic runtime downloads for `.task` model files.

### 4. Missing PyTorch Backbone Dependencies (`timm`)
* **Issue:** Loading `intel-isl/MiDaS` via PyTorch Hub failed with `ModuleNotFoundError: No module named 'timm'`, and caused terminal prompts asking for manual repo trust approval.
* **Fix:** Installed `timm` and updated model loading calls to include `trust_repo=True` inside `torch.hub.load()`.

### 5. MediaPipe Naming Syntax Mismatch
* **Issue:** `AttributeError: type object 'FaceLandmarksConnections' has no attribute 'FACE_LANDMARKS_TESSELLATION'`.
* **Fix:** Corrected the constant spelling to MediaPipe's exact naming: `FACE_LANDMARKS_TESSELATION` (single 'l').

---

##  Quick Start & Installation

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/shreyasnr18/spatial_cad_controller.git](https://github.com/shreyasnr18/spatial_cad_controller.git)
cd spatial_cad_controller
pip install -r requirements.txt