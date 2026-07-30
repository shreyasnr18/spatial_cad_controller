import math
import numpy as np
import cv2
import config


class AirCAD3DBuilder:
    """Anti-Jitter 3D Spatial Air-Modeling Engine with Rubber-Band Vector Preview and Grid Snapping."""

    def __init__(self):
        self.nodes_3d = []           # Array of committed 3D spatial points: [(x, y, z), ...]
        self.links_3d = []           # Committed 3D CAD links: [((x1,y1,z1), (x2,y2,z2)), ...]
        
        self.drag_start_pt = None    # Origin point when pinch starts
        self.current_preview_pt = None # Live rubber-band end point
        self.is_pinched_prev = False

    def snap_to_grid(self, coord_3d: tuple[float, float, float]) -> tuple[float, float, float]:
        """Snaps 3D coordinates to the nearest spatial grid interval to eliminate line wobble."""
        snap = config.GRID_SNAP_SIZE_MM
        sx = round(coord_3d[0] / snap) * snap
        sy = round(coord_3d[1] / snap) * snap
        sz = round(coord_3d[2] / snap) * snap
        return (round(sx, 1), round(sy, 1), round(sz, 1))

    def map_hand_to_3d_world(self, hand_pos_2d: tuple[int, int], z_depth: float) -> tuple[float, float, float]:
        """Maps 2D camera pixel + depth scalar into normalized 3D CAD World Space (X, Y, Z)."""
        px, py = hand_pos_2d
        
        raw_x = ((px - config.FRAME_WIDTH / 2.0) / (config.FRAME_WIDTH / 2.0)) * 220.0
        raw_y = -((py - config.FRAME_HEIGHT / 2.0) / (config.FRAME_HEIGHT / 2.0)) * 220.0
        raw_z = (z_depth - 128.0) * 1.5

        return self.snap_to_grid((raw_x, raw_y, raw_z))

    def process_air_interaction(self, current_3d_pt: tuple[float, float, float], is_pinched: bool, is_fist: bool):
        """Clean Commit-on-Release gesture state machine."""
        if is_fist:
            self.nodes_3d.clear()
            self.links_3d.clear()
            self.drag_start_pt = None
            self.current_preview_pt = None
            self.is_pinched_prev = False
            return "CLEARED"

        status = "HOVER"

        # Pinch Initiated -> Lock Start Point
        if is_pinched and not self.is_pinched_prev:
            self.drag_start_pt = current_3d_pt
            self.current_preview_pt = current_3d_pt
            status = "PINCH_START"

        # Active Pinch Drag -> Update Live Rubber-Band Line
        elif is_pinched and self.is_pinched_prev:
            self.current_preview_pt = current_3d_pt
            status = "EXTRUDING_LINE"

        # Pinch Released -> Commit Clean CAD Vector
        elif not is_pinched and self.is_pinched_prev:
            if self.drag_start_pt and self.current_preview_pt:
                # Calculate vector length
                dx = self.current_preview_pt[0] - self.drag_start_pt[0]
                dy = self.current_preview_pt[1] - self.drag_start_pt[1]
                dz = self.current_preview_pt[2] - self.drag_start_pt[2]
                dist = math.sqrt(dx*dx + dy*dy + dz*dz)

                # Only commit if movement exceeds minimum distance threshold
                if dist >= config.MIN_DRAW_DISTANCE_MM:
                    self.links_3d.append((self.drag_start_pt, self.current_preview_pt))
                    if self.drag_start_pt not in self.nodes_3d:
                        self.nodes_3d.append(self.drag_start_pt)
                    if self.current_preview_pt not in self.nodes_3d:
                        self.nodes_3d.append(self.current_preview_pt)
                    status = "LINK_COMMITTED"

            self.drag_start_pt = None
            self.current_preview_pt = None

        self.is_pinched_prev = is_pinched
        return status

    def render_3d_viewport(self, canvas_width: int = 640, canvas_height: int = 480) -> np.ndarray:
        """Renders clean CAD 3D wireframes with perspective projection."""
        viewport = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)

        # Draw Perspective Floor Grid
        center_x, center_y = canvas_width // 2, canvas_height // 2 + 60
        for i in range(-5, 6):
            cv2.line(viewport, (center_x + i * 40 - 80, center_y + 80), (center_x + i * 20 - 40, center_y - 80), (35, 35, 35), 1)
            cv2.line(viewport, (center_x - 180 + i * 15, center_y + i * 12), (center_x + 180 - i * 15, center_y + i * 12), (35, 35, 35), 1)

        # 1. Render Committed CAD Links (Solid Bright Yellow Vectors)
        for p1, p2 in self.links_3d:
            pt1_2d = (int(center_x + p1[0] + p1[2] * 0.25), int(center_y - p1[1] + p1[2] * 0.25))
            pt2_2d = (int(center_x + p2[0] + p2[2] * 0.25), int(center_y - p2[1] + p2[2] * 0.25))
            cv2.line(viewport, pt1_2d, pt2_2d, (0, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(viewport, pt1_2d, 5, (0, 165, 255), -1)
            cv2.circle(viewport, pt2_2d, 5, (0, 165, 255), -1)

        # 2. Render Live Rubber-Band Line Preview (Cyan Dashed Vector during Drag)
        if self.drag_start_pt and self.current_preview_pt:
            p1, p2 = self.drag_start_pt, self.current_preview_pt
            pt1_2d = (int(center_x + p1[0] + p1[2] * 0.25), int(center_y - p1[1] + p1[2] * 0.25))
            pt2_2d = (int(center_x + p2[0] + p2[2] * 0.25), int(center_y - p2[1] + p2[2] * 0.25))
            
            # Live Rubber-Band Line
            cv2.line(viewport, pt1_2d, pt2_2d, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(viewport, pt1_2d, 6, (255, 0, 255), -1)
            cv2.circle(viewport, pt2_2d, 6, (0, 255, 0), -1)

        # Header Metrics
        cv2.putText(viewport, "STABILIZED 3D CAD MODELSPACE (AIR-BUILD)", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.putText(viewport, f"NODES: {len(self.nodes_3d)} | COMMITTED LINKS: {len(self.links_3d)}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        return viewport