import pyautogui
import config


class WindowsInputBridge:
    """Executes OS cursor movement and actions cleanly driven by Hand Kinematics (No Eye Tracking)."""

    def __init__(self):
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.0
        self.lh_state = config.STATE_FREE_HOVER
        self.rh_state = config.STATE_FREE_HOVER

    def process_teleoperation(self, lh_data: dict, rh_data: dict, dual_data: dict):
        if dual_data["state"] == config.STATE_SYSTEM_PAUSED:
            self._release_all()
            return

        # Drive OS Cursor using active hand pointer position
        active_pos = lh_data["pos"] or rh_data["pos"]
        if active_pos:
            # Map camera workspace to screen size smoothly
            screen_x = int((active_pos[0] / config.FRAME_WIDTH) * config.SCREEN_WIDTH)
            screen_y = int((active_pos[1] / config.FRAME_HEIGHT) * config.SCREEN_HEIGHT)
            pyautogui.moveTo(screen_x, screen_y, _pause=False)

        # Left Hand Actions (Click / Drag / Right Click)
        new_lh_state = lh_data["state"]
        if new_lh_state == config.STATE_LH_CLICK_DRAG:
            if self.lh_state != config.STATE_LH_CLICK_DRAG:
                pyautogui.mouseDown(button='left')
                self.lh_state = config.STATE_LH_CLICK_DRAG
        elif new_lh_state == config.STATE_LH_RIGHT_CLICK:
            if self.lh_state != config.STATE_LH_RIGHT_CLICK:
                pyautogui.click(button='right')
                self.lh_state = config.STATE_LH_RIGHT_CLICK
        else:
            if self.lh_state == config.STATE_LH_CLICK_DRAG:
                pyautogui.mouseUp(button='left')
            self.lh_state = config.STATE_FREE_HOVER

        # Right Hand Actions (Multi-Scroll & 3D Orbit)
        new_rh_state = rh_data["state"]
        if new_rh_state == config.STATE_RH_MULTI_SCROLL:
            dx, dy = rh_data["scroll_dx"], rh_data["scroll_dy"]
            if abs(dy) > 2.0:
                pyautogui.scroll(int(dy * config.SCROLL_SENSITIVITY_V))
            if abs(dx) > 2.0:
                pyautogui.hscroll(int(dx * config.SCROLL_SENSITIVITY_H))
            self.rh_state = config.STATE_RH_MULTI_SCROLL

        elif new_rh_state == config.STATE_RH_ORBIT:
            if self.rh_state != config.STATE_RH_ORBIT:
                pyautogui.keyDown('shift')
                pyautogui.mouseDown(button='middle')
                self.rh_state = config.STATE_RH_ORBIT
        else:
            if self.rh_state == config.STATE_RH_ORBIT:
                pyautogui.mouseUp(button='middle')
                pyautogui.keyUp('shift')
            self.rh_state = config.STATE_FREE_HOVER

    def _release_all(self):
        if self.lh_state == config.STATE_LH_CLICK_DRAG:
            pyautogui.mouseUp(button='left')
        if self.rh_state == config.STATE_RH_ORBIT:
            pyautogui.mouseUp(button='middle')
            pyautogui.keyUp('shift')
        self.lh_state = config.STATE_FREE_HOVER
        self.rh_state = config.STATE_FREE_HOVER