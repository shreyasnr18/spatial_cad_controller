import cv2
import numpy as np
import ctypes
import config

# Windows API Constants (Native User32 Bindings)
GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_OVERLAPPEDWINDOW = 0x00CF0000
WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
LWA_COLORKEY = 0x00000001

user32 = ctypes.windll.user32


class TransparentDesktopOverlay:
    """Converts OpenCV windows into borderless, click-through, transparent HUD overlays on Windows."""

    def __init__(self, window_name: str = "Holographic Spatial HUD"):
        self.window_name = window_name
        self.hwnd = None

    def initialize_overlay(self):
        """Creates a borderless window and configures native Windows API layered transparency."""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, config.SCREEN_WIDTH, config.SCREEN_HEIGHT)
        cv2.moveWindow(self.window_name, 0, 0)

        # Retrieve HWND handle using native User32 call
        self.hwnd = user32.FindWindowW(None, self.window_name)

        if self.hwnd:
            # Set window styles: Borderless
            style = user32.GetWindowLongW(self.hwnd, GWL_STYLE)
            style &= ~WS_OVERLAPPEDWINDOW
            style |= WS_POPUP
            user32.SetWindowLongW(self.hwnd, GWL_STYLE, style)

            # Extended styles: Layered + Always on Top + Click-Through
            ex_style = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
            ex_style |= WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TRANSPARENT
            user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE, ex_style)

            # Set pure black (0x00000000) as the transparent color key
            user32.SetLayeredWindowAttributes(self.hwnd, 0x00000000, 0, LWA_COLORKEY)

    def render_holographic_frame(self, hud_graphics):
        """Displays graphics on transparent layer while keeping black pixels completely invisible."""
        cv2.imshow(self.window_name, hud_graphics)