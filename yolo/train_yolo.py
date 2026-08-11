from ultralytics import YOLO
import os

# Project path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to last checkpoint
MODEL_PATH = os.path.join(
    BASE_DIR,
    "saved_models",
    "earthquake_damage-2",
    "weights",
    "last.pt"
)

# Load last checkpoint
model = YOLO(MODEL_PATH)

# Resume training
model.train(resume=True)