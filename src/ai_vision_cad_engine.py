import os
import json
import base64
import threading
from io import BytesIO
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

try:
    from groq import Groq
    HAS_GROQ = True
except ImportError:
    HAS_GROQ = False

try:
    from google import genai
    from google.genai import types
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


# Supported vision models across providers
GROQ_MODELS = [
    "llama-3.2-11b-vision-instruct",
    "llama-3.2-90b-vision-instruct",
    "llama-3.2-11b-vision-preview"
]

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash"
]


CAD_JSON_PROMPT = """
You are an expert industrial 3D CAD engineer and computer vision system.
Analyze the provided image of the physical object held in front of the camera.

Identify the object precisely (e.g., Arduino Uno Rev3, NEMA17 Stepper Motor, Raspberry Pi 4, Servo Motor).
Deconstruct it into its primary structural 3D sub-components for a CAD model.

Return ONLY a valid JSON object matching this schema (no markdown formatting, no conversational text):
{
  "object_name": "Identified Object Name",
  "board_dimensions": {"width": 120.0, "height": 90.0, "thickness": 8.0},
  "components": [
    {
      "name": "Component Name (e.g., USB Type-B Port, ATmega328P IC, Header Rail)",
      "x": -35.0,  
      "y": 20.0,   
      "z": 12.0,   
      "width": 25.0,
      "height": 20.0,
      "depth": 18.0,
      "color_bgr": [220, 220, 220],
      "explode_vector": [-1.0, 0.5, 1.2],
      "pins": ["VCC", "GND", "TX", "RX"]
    }
  ]
}

Note:
- Coordinates (x, y, z) are relative to board center (0,0,0).
- Provide 6 to 10 key sub-components (connectors, microcontrollers, capacitors, headers, screws).
- Make explode_vector point outward so components disassemble cleanly in 3D space.
"""


class AIVisionCADEngine:
    """Multi-Provider AI Vision Engine with Fallback Support."""

    def __init__(self, provider: str = "auto"):
        self.provider = provider.lower()
        self.is_processing = False
        self.cad_assembly = None

        self.groq_client = None
        self.gemini_client = None

        if HAS_GROQ and os.getenv("GROQ_API_KEY"):
            self.groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        if HAS_GEMINI and os.getenv("GEMINI_API_KEY"):
            self.gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

        active = []
        if self.groq_client:
            active.append("Groq")
        if self.gemini_client:
            active.append("Gemini")

        if active:
            self.last_status = f"AI Ready ({' + '.join(active)}). PINCH finger or press SPACE."
        else:
            self.last_status = "Error: No API keys found in .env file."

    def analyze_frame_async(self, frame_bgr):
        """Triggers asynchronous API analysis in background thread."""
        if self.is_processing:
            return

        self.is_processing = True
        self.last_status = "AI Vision Analyzing Object..."
        print("\n[JARVIS AI] Sending snapshot to AI Vision Model...")
        
        thread = threading.Thread(target=self._run_analysis, args=(frame_bgr.copy(),))
        thread.daemon = True
        thread.start()

    def _query_groq(self, pil_img) -> tuple[str, str]:
        buffered = BytesIO()
        pil_img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

        for model in GROQ_MODELS:
            try:
                response = self.groq_client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": CAD_JSON_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{img_str}"},
                                },
                            ],
                        }
                    ],
                    response_format={"type": "json_object"}
                )
                return response.choices[0].message.content, f"Groq ({model})"
            except Exception as e:
                print(f"[Groq Model {model} Failed]: {e}")
        return "", ""

    def _query_gemini(self, pil_img) -> tuple[str, str]:
        for model in GEMINI_MODELS:
            try:
                response = self.gemini_client.models.generate_content(
                    model=model,
                    contents=[pil_img, CAD_JSON_PROMPT],
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        response_mime_type="application/json"
                    )
                )
                return response.text, f"Gemini ({model})"
            except Exception as e:
                print(f"[Gemini Model {model} Failed]: {e}")
        return "", ""

    def _run_analysis(self, frame_bgr):
        try:
            h, w, _ = frame_bgr.shape
            crop = frame_bgr[int(h * 0.05):int(h * 0.95), int(w * 0.05):int(w * 0.95)]

            rgb_frame = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            raw_json_str, engine_used = "", ""

            # Attempt Groq
            if (self.provider in ["groq", "auto"]) and self.groq_client:
                raw_json_str, engine_used = self._query_groq(pil_img)

            # Fallback to Gemini
            if not raw_json_str and (self.provider in ["gemini", "auto"]) and self.gemini_client:
                raw_json_str, engine_used = self._query_gemini(pil_img)

            if raw_json_str:
                cleaned_json = raw_json_str.strip()
                if cleaned_json.startswith("```"):
                    cleaned_json = cleaned_json.split("\n", 1)[1].rsplit("\n", 1)[0]

                data = json.loads(cleaned_json)
                self.cad_assembly = data
                obj_name = data.get('object_name', 'Identified Object')
                self.last_status = f"[{engine_used}] 3D CAD: {obj_name}"
                print(f"[JARVIS AI SUCCESS] Generated 3D CAD Assembly for: {obj_name}")
                print(f"[Components Found]: {len(data.get('components', []))} sub-assemblies.")
            else:
                self.last_status = "AI API Error: Check terminal logs for API key or model details."
                print("[JARVIS AI ERROR] All AI vision models returned empty or failed.")

        except Exception as e:
            self.last_status = f"AI Error: {str(e)[:45]}"
            print(f"[AI Vision Exception]: {e}")

        finally:
            self.is_processing = False