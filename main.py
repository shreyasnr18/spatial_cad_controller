import cv2
import math
import time
import numpy as np
import config
from src.gesture_engine import BimanualGestureEngine
from src.os_bridge import WindowsInputBridge
from src.autocad_bridge import AutoCADBridge
from src.face_3d_engine import Face3DDigitalTwinEngine
from src.advanced_face_sculpt_engine import AdvancedFaceSculptEngine


def main():
    print("=" * 80)
    print("  JARVIS REAL-TIME DENSE FACIAL GEOMETRY SCULPTING & RECONSTRUCTION  ")
    print("=" * 80)

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    hand_engine = BimanualGestureEngine()
    face_engine = Face3DDigitalTwinEngine()
    os_bridge = WindowsInputBridge()
    acad_bridge = AutoCADBridge()
    sculpt_engine = AdvancedFaceSculptEngine()

    acad_connected = acad_bridge.connect()
    start_time = time.time()
    prev_frame_time = start_time

    model_rotation = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        current_time = time.time() - start_time

        frame = face_engine.process_frame(frame)

        if face_engine.is_face_detected and face_engine.last_face_landmarks is not None:
            sculpt_engine.process_advanced_depth_sculpt(
                frame,
                face_engine.last_face_landmarks,
                face_engine.last_face_rect
            )

        frame, lh_data, rh_data, dual_data = hand_engine.process_frame(frame, timestamp_sec=current_time)

        if rh_data.get("is_fist", False):
            model_rotation = (model_rotation + 3.0) % 360.0

        if sculpt_engine.is_face_locked:
            viewport_3d = sculpt_engine.render_solid_shaded_sculpt_viewport(canvas_w=640, canvas_h=480, rotation_deg=model_rotation)
        else:
            viewport_3d = face_engine.render_3d_face_viewport(canvas_w=640, canvas_h=480, rotation_deg=model_rotation)

        os_bridge.process_teleoperation(lh_data, rh_data, dual_data)

        frame_delta = time.time() - prev_frame_time
        fps = 1.0 / (frame_delta + 1e-6)
        prev_frame_time = time.time()

        cv2.rectangle(frame, (10, 10), (460, 100), (15, 15, 15), -1)
        cv2.rectangle(frame, (10, 10), (460, 100), (80, 80, 80), 1)

        cv2.putText(frame, f"FACIAL SCULPT: {'DENSE LOCK (MiDaS)' if sculpt_engine.is_face_locked else 'SEARCHING...'}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if sculpt_engine.is_face_locked else (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {int(fps)} | AutoCAD Sync: {'ACTIVE' if acad_connected else 'STANDALONE'}",
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        cv2.putText(frame, "[Captures unique nose shape & eye socket depth in real time | RH Fist = Orbit]",
                    (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

        combined_display = np.hstack((frame, viewport_3d))
        cv2.imshow("JARVIS Dense Facial Sculpting Workstation", combined_display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()