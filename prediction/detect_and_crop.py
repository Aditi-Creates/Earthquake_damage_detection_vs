import os
import cv2
from ultralytics import YOLO

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "saved_models",
    "earthquake_damage-2",
    "weights",
    "best.pt"
)

INPUT_FOLDER = os.path.join(
    BASE_DIR,
    "dataset",
    "raw",
    "damage",
    "images"
)

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "results",
    "cropped_regions"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLO model
model = YOLO(MODEL_PATH)

# Confidence threshold
CONFIDENCE = 0.25

count = 0

# Process each image
for image_name in os.listdir(INPUT_FOLDER):

    if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    image_path = os.path.join(INPUT_FOLDER, image_name)

    image = cv2.imread(image_path)

    if image is None:
        continue

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        verbose=False
    )

    for result in results:

        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            class_id = int(box.cls[0])

            class_name = model.names[class_id]

            class_folder = os.path.join(
                OUTPUT_FOLDER,
                class_name.replace("/", "_")
            )

            os.makedirs(class_folder, exist_ok=True)

            filename = f"{count:06d}.jpg"

            save_path = os.path.join(
                class_folder,
                filename
            )

            cv2.imwrite(save_path, crop)

            count += 1

print("\nDetection and Cropping Completed Successfully")

print(f"Total Cropped Regions : {count}")

print(f"Saved At : {OUTPUT_FOLDER}")