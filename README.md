# JARVIS Spatial CAD Controller & 3D Facial Digital Twin

An industrial-grade spatial perception workstation built in Python. It features real-time 3D facial geometry sculpting (powered by MediaPipe Face Tasks & MiDaS monocular depth warping), bimanual hand gesture CAD teleoperation, and AI-driven 3D component reconstruction.

---

## 📸 Real-Time 3D Facial Sculpting Showcase

The system extracts 478 3D spatial facial landmarks and applies dense AI depth warping to capture unique facial topography, nose structure, eye socket depth, and expressive deformations in real time.

| Neutral Pose Lock | Expression & Open Mouth |
| :---: | :---: |
| <img src="assets/straight .png" width="400" alt="Straight Pose"> | <img src="assets/yawn face.png" width="400" alt="Yawn Face Pose"> |
| **Left Spatial Tilt** | **Right Spatial Tilt** |
| <img src="assets/left tilt.png" width="400" alt="Left Tilt Pose"> | <img src="assets/right tilt.png" width="400" alt="Right Tilt Pose"> |

---

## ✨ Key Features

- **Dense 3D Facial Digital Twin:** Captures millimeter-scale facial volume, mouth deformation, and head yaw/pitch/roll rotations at high FPS.
- **AI Monocular Depth Warping:** Integrates MiDaS neural depth estimation to warp MediaPipe topological meshes for individual facial features.
- **Bimanual Gesture Controls:** 
  - **Right Hand Fist:** $360^\circ$ spatial orbit of 3D models.
  - **Dual Pinch & Spread:** Real-time 3D exploded view disassembly and spatial zoom.
- **Multimodal AI CAD Reconstruction:** Groq LLaMA 3.2 Vision and Gemini 2.5 Flash integration for snapshot-to-CAD component generation.

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install required dependencies:

```bash
git clone [https://github.com/shreyasnr18/spatial_cad_controller.git](https://github.com/shreyasnr18/spatial_cad_controller.git)
cd spatial_cad_controller
pip install -r requirements.txt
```

### 2. Configure Environment Keys
Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
```

### 3. Run the Workstation
```bash
python main.py
```