# =====================================================
# Earthquake Damage Detection and Severity Assessment
# YOLOv8 + CNN Classifier Pipeline (MobileNetV2 / EfficientNetB0)
# =====================================================

import os
import json
import cv2
import numpy as np

from datetime import datetime

from ultralytics import YOLO

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# =====================================================
# CHOOSE WHICH CLASSIFIER TO RUN THIS PREDICTION WITH
# =====================================================

# Options: "mobilenetv2" or "efficientnetb0"
MODEL_CHOICE = "efficientnetb0"

# =====================================================
# Project Directory
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# =====================================================
# YOLO Model Path (retrained, cleaned dataset)
# =====================================================

YOLO_MODEL_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "yolo_v2_retrain",
    "cleaned_640_80ep-3",
    "weights",
    "best.pt"
)

YOLO_CONFIDENCE = 0.35

# =====================================================
# Classifier Config: paths + correct preprocessing per model
# =====================================================

if MODEL_CHOICE == "mobilenetv2":

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    CLASSIFIER_MODEL_PATH = os.path.join(
        BASE_DIR,
        "saved_models",
        "2026-07-06_13-28-15",
        "mobilenetv2_best.keras"
    )

    CLASS_NAMES_PATH = os.path.join(
        BASE_DIR,
        "saved_models",
        "2026-07-06_13-28-15",
        "class_names.json"
    )

elif MODEL_CHOICE == "efficientnetb0":

    from tensorflow.keras.applications.efficientnet import preprocess_input

    # UPDATE this timestamp to match your latest EfficientNetB0 run folder
    EFFNET_RUN = "2026-07-08_08-37-13"

    CLASSIFIER_MODEL_PATH = os.path.join(
        BASE_DIR,
        "reports",
        "efficientnetb0_reports",
        EFFNET_RUN,
        "efficientnetb0_best.keras"
    )

    CLASS_NAMES_PATH = os.path.join(
        BASE_DIR,
        "reports",
        "efficientnetb0_reports",
        EFFNET_RUN,
        "class_names.json"
    )

else:
    raise ValueError(f"Unknown MODEL_CHOICE: {MODEL_CHOICE}")

# =====================================================
# Sample Image Folder
# =====================================================

IMAGE_FOLDER = os.path.join(BASE_DIR, "sample_images")

# =====================================================
# Output Folder (tagged with which model was used)
# =====================================================

RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

OUTPUT_FOLDER = os.path.join(
    BASE_DIR,
    "prediction_reports",
    f"{MODEL_CHOICE}_{RUN_NAME}"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# Load YOLOv8
# =====================================================

print("\nLoading YOLOv8 Model...")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("YOLOv8 Loaded Successfully")
print(f"YOLO weights: {YOLO_MODEL_PATH}")

# =====================================================
# Load Classifier
# NOTE: compile=False is required. Both models were saved after training
# with a custom loss function (class-balanced focal loss for
# EfficientNetB0). Keras cannot automatically deserialize a custom loss
# function on load unless compilation is skipped. Safe for inference-only
# use since we never call .fit()/.evaluate() here.
# =====================================================

print(f"\nLoading {MODEL_CHOICE} Model...")
classifier = load_model(CLASSIFIER_MODEL_PATH, compile=False)
print(f"{MODEL_CHOICE} Loaded Successfully")
print(f"Classifier weights: {CLASSIFIER_MODEL_PATH}")

# =====================================================
# Damage Classes
# Loaded directly from class_names.json saved during training, so the
# class index order always matches exactly what the model was trained on.
# =====================================================

with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

print(f"\nClass order loaded from: {CLASS_NAMES_PATH}")
for idx, name in enumerate(CLASS_NAMES):
    print(f"  {idx} : {name}")

# =====================================================
# Severity Levels
# =====================================================

SEVERITY_LEVELS = [
    "NO DAMAGE",
    "LOW DAMAGE",
    "MODERATE DAMAGE",
    "HIGH DAMAGE",
    "SEVERE DAMAGE"
]

# =====================================================
# Damage Weights (severity contribution per class)
# Keys must exactly match CLASS_NAMES entries above.
# =====================================================

DAMAGE_WEIGHTS = {
    "Non structural damage": 1,
    "Crack": 2,
    "Leaching": 2,
    "Debris": 3,
    "Spalling": 4,
    "Corrosion_Exposed rebar": 4,
    "Other damage_mechanism": 5
}

for name in CLASS_NAMES:
    if name not in DAMAGE_WEIGHTS:
        print(f"WARNING: '{name}' has no entry in DAMAGE_WEIGHTS, defaulting to weight=1")

# =====================================================
# Only classify detections above this confidence to avoid weak/uncertain
# region counts inflating severity. Region is still drawn on the image,
# but excluded from the severity calculation if below this threshold.
# =====================================================

MIN_CLASSIFY_CONFIDENCE = 0.40

# =====================================================
# Area-boost factor: a large damaged region should contribute more to
# severity than a tiny one, even at the same classifier confidence.
# region_area_fraction ranges 0.0-1.0 (fraction of full image covered).
# area_boost formula gives up to +150% weight for very large regions.
# =====================================================

def area_boost(region_area_fraction):
    return 1 + min(region_area_fraction * 3, 1.5)

# =====================================================
# Supported Image Formats
# =====================================================

SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

image_files = [
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith(SUPPORTED_FORMATS)
]

if len(image_files) == 0:
    print("\nNo Images Found")
    raise SystemExit

print("\n========================================")
print("Earthquake Damage Detection")
print("========================================")
print(f"Model              : {MODEL_CHOICE}")
print(f"YOLO Confidence    : {YOLO_CONFIDENCE}")
print(f"Min Classify Conf. : {MIN_CLASSIFY_CONFIDENCE}")
print(f"Total Images       : {len(image_files)}")
print(f"Output Folder      : {OUTPUT_FOLDER}")
print("========================================")

damaged_images = 0
no_damage_images = 0

# =====================================================
# Process Each Image
# =====================================================

for image_name in image_files:

    print("\n========================================")
    print(f"Processing : {image_name}")
    print("========================================")

    image_path = os.path.join(IMAGE_FOLDER, image_name)
    image = cv2.imread(image_path)

    if image is None:
        print("Unable to Read Image")
        continue

    output_image = image.copy()
    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width

    print("\nRunning YOLOv8 Detection...")

    results = yolo_model.predict(
        source=image,
        conf=YOLO_CONFIDENCE,
        save=False,
        verbose=False
    )

    boxes = results[0].boxes

    crop_images = []
    crop_locations = []
    total_damage_area = 0
    processed_images = []

    if len(boxes) == 0:
        print("No Damage Detected")
    else:
        print(f"Damage Regions Detected : {len(boxes)}")

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(image_width, int(x2))
            y2 = min(image_height, int(y2))

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_locations.append((x1, y1, x2, y2))
            crop_images.append(crop)
            total_damage_area += (x2 - x1) * (y2 - y1)

        print(f"Valid Crops : {len(crop_images)}")

        for crop in crop_images:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224))
            rgb = img_to_array(rgb)
            rgb = preprocess_input(rgb)
            processed_images.append(rgb)

        print("Preprocessing Completed")

    # =====================================================
    # Classify Damage Regions
    # =====================================================

    print("\nClassifying Damage Regions...\n")

    report_lines = []
    report_lines.append(f"Model Used : {MODEL_CHOICE}")
    report_lines.append(f"Image Name : {image_name}")
    report_lines.append(f"Total Regions Detected : {len(processed_images)}")
    report_lines.append("")

    damage_scores = []
    counted_region_count = 0

    for i, crop in enumerate(processed_images):
        crop_batch = np.expand_dims(crop, axis=0)

        prediction = classifier.predict(crop_batch, verbose=0)
        class_index = np.argmax(prediction)
        confidence = float(np.max(prediction))
        damage_name = CLASS_NAMES[class_index]

        x1, y1, x2, y2 = crop_locations[i]
        region_area = (x2 - x1) * (y2 - y1)
        region_area_fraction = region_area / image_area if image_area > 0 else 0

        if confidence < MIN_CLASSIFY_CONFIDENCE:
            box_color = (0, 165, 255)
            note = " (below confidence threshold, excluded from severity)"
        else:
            box_color = (0, 255, 0)
            note = ""
            weight = DAMAGE_WEIGHTS.get(damage_name, 1)
            boost = area_boost(region_area_fraction)
            damage_scores.append(weight * confidence * boost)
            counted_region_count += 1

        cv2.rectangle(output_image, (x1, y1), (x2, y2), box_color, 2)
        label = f"{damage_name} ({confidence*100:.2f}%)"
        cv2.putText(
            output_image, label, (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2
        )

        print("----------------------------------------")
        print(f"Region      : {i+1}")
        print(f"Damage Type : {damage_name}")
        print(f"Confidence  : {confidence*100:.2f}%{note}")
        print(f"Region Area : {region_area_fraction*100:.2f}% of image")

        report_lines.append(f"Region {i+1}")
        report_lines.append(f"Damage Type : {damage_name}")
        report_lines.append(f"Confidence  : {confidence*100:.2f}%{note}")
        report_lines.append(f"Region Area : {region_area_fraction*100:.2f}% of image")
        report_lines.append("")

    # =====================================================
    # Severity Estimation (point-based, area-weighted)
    # =====================================================

    damage_percentage = (total_damage_area / image_area) * 100 if image_area > 0 else 0
    average_damage_score = np.mean(damage_scores) if len(damage_scores) > 0 else 0
    number_of_regions = counted_region_count

    if number_of_regions == 0:
        severity = SEVERITY_LEVELS[0]
        total_points = 0
    else:
        if damage_percentage < 2:
            coverage_pts = 0
        elif damage_percentage < 5:
            coverage_pts = 1
        elif damage_percentage < 15:
            coverage_pts = 2
        elif damage_percentage < 35:
            coverage_pts = 3
        else:
            coverage_pts = 4

        # Score thresholds adjusted upward slightly since area_boost can
        # now push average_damage_score above the old max of ~5.
        if average_damage_score <= 1.5:
            score_pts = 0
        elif average_damage_score <= 2.7:
            score_pts = 1
        elif average_damage_score <= 4.2:
            score_pts = 2
        elif average_damage_score <= 6.0:
            score_pts = 3
        else:
            score_pts = 4

        if number_of_regions <= 2:
            region_pts = 1
        elif number_of_regions <= 5:
            region_pts = 2
        elif number_of_regions <= 10:
            region_pts = 3
        else:
            region_pts = 4

        total_points = coverage_pts + score_pts + region_pts

        if total_points <= 3:
            severity = SEVERITY_LEVELS[1]
        elif total_points <= 6:
            severity = SEVERITY_LEVELS[2]
        elif total_points <= 9:
            severity = SEVERITY_LEVELS[3]
        else:
            severity = SEVERITY_LEVELS[4]

    severity_color = (0, 0, 255) if severity in ("HIGH DAMAGE", "SEVERE DAMAGE") else (0, 140, 255)

    cv2.putText(
        output_image, f"Severity : {severity}", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1, severity_color, 3
    )

    print()
    print(f"Damage Coverage      : {damage_percentage:.2f}%")
    print(f"Average Score        : {average_damage_score:.2f}")
    print(f"Counted Regions      : {number_of_regions} (of {len(processed_images)} detected)")
    print(f"Severity Points      : {total_points} / 12")
    print(f"Severity             : {severity}")

    report_lines.append("")
    report_lines.append(f"Damage Coverage : {damage_percentage:.2f}%")
    report_lines.append(f"Average Damage Score (area-weighted) : {average_damage_score:.2f}")
    report_lines.append(f"Counted Regions (>= {MIN_CLASSIFY_CONFIDENCE*100:.0f}% conf.) : {number_of_regions} of {len(processed_images)} detected")
    report_lines.append(f"Severity Points : {total_points} / 12")
    report_lines.append(f"Severity Level : {severity}")

    if severity == "NO DAMAGE":
        no_damage_images += 1
    else:
        damaged_images += 1

    # =====================================================
    # Save Outputs
    # =====================================================

    base_name = os.path.splitext(image_name)[0]

    prediction_image_path = os.path.join(OUTPUT_FOLDER, base_name + "_prediction.jpg")
    cv2.imwrite(prediction_image_path, output_image)

    prediction_report_path = os.path.join(OUTPUT_FOLDER, base_name + "_report.txt")
    with open(prediction_report_path, "w") as file:
        for line in report_lines:
            file.write(line + "\n")

    print()
    print("Prediction Completed")
    print(f"Prediction Image  : {prediction_image_path}")
    print(f"Prediction Report : {prediction_report_path}")
    print("----------------------------------------")

# =====================================================
# Overall Summary
# =====================================================

total_images = len(image_files)

summary_path = os.path.join(OUTPUT_FOLDER, "summary_report.txt")

with open(summary_path, "w") as file:
    file.write("Earthquake Damage Detection Summary\n")
    file.write("=" * 40 + "\n\n")
    file.write(f"Model Used         : {MODEL_CHOICE}\n")
    file.write(f"YOLO Confidence    : {YOLO_CONFIDENCE}\n")
    file.write(f"Min Classify Conf. : {MIN_CLASSIFY_CONFIDENCE}\n")
    file.write(f"Total Images       : {total_images}\n")
    file.write(f"Damaged Images     : {damaged_images}\n")
    file.write(f"No Damage Images   : {no_damage_images}\n")
    file.write(f"Prediction Folder  : {OUTPUT_FOLDER}\n")

print()
print("========================================")
print("Prediction Summary")
print("========================================")
print(f"Model Used        : {MODEL_CHOICE}")
print(f"Total Images      : {total_images}")
print(f"Damaged Images    : {damaged_images}")
print(f"No Damage Images  : {no_damage_images}")
print()
print(f"Results Folder : {OUTPUT_FOLDER}")
print(f"Summary Report : {summary_path}")
print()
print("Prediction Completed Successfully")
print("========================================")