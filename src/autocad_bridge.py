import win32com.client
import pythoncom
import config

class AutoCADBridge:
    """Connects directly to active AutoCAD session for WCS mapping and live geometry generation."""

    def __init__(self):
        self.acad = None
        self.doc = None
        self.model = None
        self.active = False

    def connect(self) -> bool:
        """Initializes ActiveX connection to AutoCAD ModelSpace."""
        try:
            self.acad = win32com.client.Dispatch("AutoCAD.Application")
            self.acad.Visible = True
            self.doc = self.acad.ActiveDocument
            self.model = self.doc.ModelSpace
            self.active = True
            print("[AutoCAD Bridge] COM Pipeline active. Connected to ModelSpace.")
            return True
        except Exception as e:
            print(f"[AutoCAD Bridge] Standalone mode active (AutoCAD bypassed: {e}).")
            self.active = False
            return False

    def _to_variant_pt(self, x: float, y: float, z: float = 0.0):
        """Formats coordinates into COM Variant double array."""
        return win32com.client.VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, (x, y, z))

    def pixel_to_cad_coords(self, screen_x: int, screen_y: int) -> tuple[float, float]:
        """Translates screen pixel coordinates to AutoCAD World Coordinate System (WCS)."""
        cad_x = config.CAD_WORLD_ORIGIN_X + (screen_x * config.CAD_SCALE_FACTOR)
        cad_y = config.CAD_WORLD_ORIGIN_Y + ((config.SCREEN_HEIGHT - screen_y) * config.CAD_SCALE_FACTOR)
        return round(cad_x, 2), round(cad_y, 2)