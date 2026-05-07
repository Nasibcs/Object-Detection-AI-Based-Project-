"""
Project-wide settings for paths, default model, and detection thresholds.
Adjust these values or override via the GUI / CLI as needed.
"""

from pathlib import Path

# Project root (directory containing this file)
PROJECT_ROOT = Path(__file__).resolve().parent

# All saved images and videos go here (created automatically if missing)
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Default Ultralytics pretrained weights (downloaded on first use)
DEFAULT_MODEL = "yolov8n.pt"

# Common YOLOv8 variants for quick switching in the UI
YOLO_MODEL_CHOICES = (
    "yolov8n.pt",  # nano — fastest, lower accuracy
    "yolov8s.pt",  # small
    "yolov8m.pt",  # medium
    "yolov8l.pt",  # large
    "yolov8x.pt",  # extra large — slowest, highest accuracy
)

# Default inference settings (YOLO uses these if not overridden per-call)
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45

# GUI confidence slider range (Ultralytics accepts 0–1)
CONFIDENCE_MIN = 0.1
CONFIDENCE_MAX = 1.0

# Webcam default index (0 = first camera)
DEFAULT_CAMERA_INDEX = 0

# Preview / recording size hints (actual stream may differ)
PREVIEW_MAX_WIDTH = 960

# this is a comment just for checking the changes