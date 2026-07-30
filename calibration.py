import os
import sys

# Automatically append project root directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import config

# 4-Point Homography Calibration Tool for Beam Splitter Alignments
calib_points = []


def mouse_click_handler(event, x, y, flags, param):
    global calib_points
    if event == cv2.EVENT_LBUTTONDOWN and len(calib_points) < 4:
        calib_points.append((x, y))
        print(f"[Calibration] Point {len(calib_points)} registered at: ({x}, {y})")


def run_calibration():
    global calib_points
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    cv2.namedWindow("Beam Splitter Spatial Calibration")
    cv2.setMouseCallback("Beam Splitter Spatial Calibration", mouse_click_handler)

    print("=" * 70)
    print("  BEAM SPLITTER SPATIAL CALIBRATION UTILITY  ")
    print("  Click the 4 corners of your floating display on screen:  ")
    print("  1. Top-Left  |  2. Top-Right  |  3. Bottom-Right  |  4. Bottom-Left  ")
    print("=" * 70)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Draw clicked calibration corners
        for i, pt in enumerate(calib_points):
            cv2.circle(frame, pt, 6, (0, 255, 0), -1)
            cv2.putText(frame, f"P{i+1}", (pt[0] + 10, pt[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if len(calib_points) == 4:
            # Source points from camera view
            src_pts = np.float32(calib_points)
            # Destination points mapped to full screen resolution
            dst_pts = np.float32([
                [0, 0],
                [config.SCREEN_WIDTH, 0],
                [config.SCREEN_WIDTH, config.SCREEN_HEIGHT],
                [0, config.SCREEN_HEIGHT]
            ])

            matrix = cv2.findHomography(src_pts, dst_pts)[0]
            np.save("spatial_calibration.npy", matrix)
            print("\n[SUCCESS] Homography matrix saved to 'spatial_calibration.npy'.")
            print("You can now close this window and run main.py.")
            break

        cv2.putText(frame, f"Click 4 Floating Corners ({len(calib_points)}/4 Registered)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Beam Splitter Spatial Calibration", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_calibration()