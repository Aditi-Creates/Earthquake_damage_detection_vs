# =====================================================
# Ensemble Test
# Compares MobileNetV2, EfficientNetB0, and a soft-voting
# ensemble (averaged softmax outputs) on the same 8 test
# images used in Section 4.4.1's classifier agreement study.
#
# Run from project root:
#   python ensemble_test.py
# =====================================================

import os
import json
import cv2
import numpy as np

from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.preprocessing.image import img_to_array

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# EDIT THESE to match your actual best model run folders
# =====================================================

YOLO_MODEL_PATH = os.path.join(
    BASE_DIR, "reports", "yolo_v2_retrain", "cleaned_640_80ep-3", "weights", "best.pt"
)

MOBILENET_RUN_PATH = os.path.join(
    BASE_DIR, "reports", "mobilenetv2_v2_reports", "2026-07-08_14-23-49"
)
MOBILENET_MODEL_PATH = os.path.join(MOBILENET_RUN_PATH, "mobilenetv2_v2_best.keras")
MOBILENET_CLASSES_PATH = os.path.join(MOBILENET_RUN_PATH, "class_names.json")

EFFNET_RUN_PATH = os.path.join(
    BASE_DIR, "reports", "efficientnetb0_reports", "2026-07-08_08-37-13"
)
EFFNET_MODEL_PATH = os.path.join(EFFNET_RUN_PATH, "efficientnetb0_best.keras")
EFFNET_CLASSES_PATH = os.path.join(EFFNET_RUN_PATH, "class_names.json")

IMAGE_FOLDER = os.path.join(BASE_DIR, "sample_images")
YOLO_CONFIDENCE = 0.35
MIN_CLASSIFY_CONFIDENCE = 0.40
IMAGE_SIZE = (224, 224)

from datetime import datetime
RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "ensemble_test", RUN_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

output_lines = []  # collects everything that gets printed, for saving to file

def log(text=""):
    print(text)
    output_lines.append(text)

SEVERITY_LEVELS = ["NO DAMAGE", "LOW DAMAGE", "MODERATE DAMAGE", "HIGH DAMAGE", "SEVERE DAMAGE"]

DAMAGE_WEIGHTS = {
    "Non structural damage": 1,
    "Crack": 2,
    "Leaching": 2,
    "Debris": 3,
    "Spalling": 4,
    "Corrosion_Exposed rebar": 4,
    "Other damage_mechanism": 5
}


def area_boost(region_area_fraction):
    return 1 + min(region_area_fraction * 3, 1.5)


def estimate_severity(damage_percentage, average_damage_score, number_of_regions):
    if number_of_regions == 0:
        return "NO DAMAGE", 0
    coverage_pts = 0 if damage_percentage < 2 else 1 if damage_percentage < 5 \
        else 2 if damage_percentage < 15 else 3 if damage_percentage < 35 else 4
    score_pts = 0 if average_damage_score <= 1.5 else 1 if average_damage_score <= 2.7 \
        else 2 if average_damage_score <= 4.2 else 3 if average_damage_score <= 6.0 else 4
    region_pts = 1 if number_of_regions <= 2 else 2 if number_of_regions <= 5 \
        else 3 if number_of_regions <= 10 else 4
    total_points = coverage_pts + score_pts + region_pts
    if total_points <= 3:
        severity = SEVERITY_LEVELS[1]
    elif total_points <= 6:
        severity = SEVERITY_LEVELS[2]
    elif total_points <= 9:
        severity = SEVERITY_LEVELS[3]
    else:
        severity = SEVERITY_LEVELS[4]
    return severity, total_points


log("Loading YOLOv8...")
yolo_model = YOLO(YOLO_MODEL_PATH)
log("Loading MobileNetV2...")
mobilenet_model = load_model(MOBILENET_MODEL_PATH, compile=False)
with open(MOBILENET_CLASSES_PATH, "r") as f:
    mobilenet_classes = json.load(f)
log("Loading EfficientNetB0...")
effnet_model = load_model(EFFNET_MODEL_PATH, compile=False)
with open(EFFNET_CLASSES_PATH, "r") as f:
    effnet_classes = json.load(f)

log(f"MobileNetV2 class order : {mobilenet_classes}")
log(f"EfficientNetB0 class order: {effnet_classes}")

if mobilenet_classes != effnet_classes:
    log("\nWARNING: class orders differ between the two models!")
    log("Ensemble averaging requires identical class ordering.\n")

CLASS_NAMES = effnet_classes  # assumed matching; warned above if not

image_files = sorted([
    f for f in os.listdir(IMAGE_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

log(f"\nTotal test images: {len(image_files)}\n")
log("=" * 90)

agreement_counts = {"mobilenet_vs_effnet": 0, "mobilenet_vs_ensemble": 0, "effnet_vs_ensemble": 0}
total_images_with_damage = 0

for image_name in image_files:
    image_path = os.path.join(IMAGE_FOLDER, image_name)
    image = cv2.imread(image_path)
    if image is None:
        continue

    image_height, image_width = image.shape[:2]
    image_area = image_height * image_width

    results = yolo_model.predict(source=image, conf=YOLO_CONFIDENCE, save=False, verbose=False)
    boxes = results[0].boxes

    if len(boxes) == 0:
        log(f"\n{image_name}: No damage detected (all three approaches agree: NO DAMAGE)")
        continue

    total_images_with_damage += 1

    mobilenet_scores, effnet_scores, ensemble_scores = [], [], []
    mobilenet_count, effnet_count, ensemble_count = 0, 0, 0
    total_damage_area = 0
    region_details = []

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(image_width, int(x2)), min(image_height, int(y2))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        total_damage_area += (x2 - x1) * (y2 - y1)
        region_area_fraction = ((x2 - x1) * (y2 - y1)) / image_area if image_area > 0 else 0
        boost = area_boost(region_area_fraction)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, IMAGE_SIZE)
        rgb = img_to_array(rgb)

        mob_input = np.expand_dims(mobilenet_preprocess(rgb.copy()), axis=0)
        eff_input = np.expand_dims(effnet_preprocess(rgb.copy()), axis=0)

        mob_pred = mobilenet_model.predict(mob_input, verbose=0)[0]
        eff_pred = effnet_model.predict(eff_input, verbose=0)[0]
        ens_pred = (mob_pred + eff_pred) / 2.0

        mob_idx, eff_idx, ens_idx = np.argmax(mob_pred), np.argmax(eff_pred), np.argmax(ens_pred)
        mob_conf, eff_conf, ens_conf = mob_pred[mob_idx], eff_pred[eff_idx], ens_pred[ens_idx]
        mob_name, eff_name, ens_name = CLASS_NAMES[mob_idx], CLASS_NAMES[eff_idx], CLASS_NAMES[ens_idx]

        region_details.append({
            "mobilenet": (mob_name, mob_conf), "effnet": (eff_name, eff_conf), "ensemble": (ens_name, ens_conf)
        })

        if mob_conf >= MIN_CLASSIFY_CONFIDENCE:
            mobilenet_scores.append(DAMAGE_WEIGHTS.get(mob_name, 1) * mob_conf * boost)
            mobilenet_count += 1
        if eff_conf >= MIN_CLASSIFY_CONFIDENCE:
            effnet_scores.append(DAMAGE_WEIGHTS.get(eff_name, 1) * eff_conf * boost)
            effnet_count += 1
        if ens_conf >= MIN_CLASSIFY_CONFIDENCE:
            ensemble_scores.append(DAMAGE_WEIGHTS.get(ens_name, 1) * ens_conf * boost)
            ensemble_count += 1

    damage_pct = (total_damage_area / image_area) * 100 if image_area > 0 else 0

    mob_sev, _ = estimate_severity(damage_pct, np.mean(mobilenet_scores) if mobilenet_scores else 0, mobilenet_count)
    eff_sev, _ = estimate_severity(damage_pct, np.mean(effnet_scores) if effnet_scores else 0, effnet_count)
    ens_sev, _ = estimate_severity(damage_pct, np.mean(ensemble_scores) if ensemble_scores else 0, ensemble_count)

    log(f"\n{image_name}  (coverage: {damage_pct:.1f}%, {len(boxes)} region(s) detected)")
    for i, r in enumerate(region_details):
        m, e, en = r["mobilenet"], r["effnet"], r["ensemble"]
        flag = "  <-- DISAGREEMENT" if m[0] != e[0] else ""
        log(f"  Region {i+1}: MobileNetV2={m[0]} ({m[1]*100:.1f}%) | "
              f"EfficientNetB0={e[0]} ({e[1]*100:.1f}%) | "
              f"Ensemble={en[0]} ({en[1]*100:.1f}%){flag}")

    log(f"  Severity -> MobileNetV2: {mob_sev} | EfficientNetB0: {eff_sev} | Ensemble: {ens_sev}")

    if mob_sev == eff_sev:
        agreement_counts["mobilenet_vs_effnet"] += 1
    if mob_sev == ens_sev:
        agreement_counts["mobilenet_vs_ensemble"] += 1
    if eff_sev == ens_sev:
        agreement_counts["effnet_vs_ensemble"] += 1

log("\n" + "=" * 90)
log("SUMMARY")
log("=" * 90)
log(f"Images with detected damage: {total_images_with_damage}")
log(f"MobileNetV2 vs EfficientNetB0 severity agreement : {agreement_counts['mobilenet_vs_effnet']}/{total_images_with_damage}")
log(f"MobileNetV2 vs Ensemble severity agreement       : {agreement_counts['mobilenet_vs_ensemble']}/{total_images_with_damage}")
log(f"EfficientNetB0 vs Ensemble severity agreement     : {agreement_counts['effnet_vs_ensemble']}/{total_images_with_damage}")
log("=" * 90)

report_path = os.path.join(OUTPUT_DIR, "ensemble_test_report.txt")
with open(report_path, "w") as f:
    f.write("\n".join(output_lines))

print(f"\nFull report saved to: {report_path}")