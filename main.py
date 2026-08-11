# =====================================================
# Unified Main Script
# Loads YOLOv8 + EfficientNetB0 ONCE, then processes every
# image in sample_images/ without any redundant model reloading.
# This replaces running predict_damage_mobilenetv2.py and
# predict_damage_efficientv2.py separately, which each reload
# YOLO independently and roughly double total runtime.
# =====================================================

import os
from datetime import datetime
import cv2

from inference import get_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_FOLDER = os.path.join(BASE_DIR, "sample_images")

RUN_NAME = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "prediction_reports", RUN_NAME)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

SUPPORTED_FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def main():
    print("Initializing inference engine (models load once here)...")
    engine = get_engine()
    print("Ready.\n")

    image_files = [
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith(SUPPORTED_FORMATS)
    ]

    if not image_files:
        print("No images found in sample_images/")
        return

    print(f"Total images: {len(image_files)}")
    print(f"Output folder: {OUTPUT_FOLDER}\n")

    damaged_count = 0
    no_damage_count = 0

    for image_name in image_files:
        print(f"Processing: {image_name}")
        image_path = os.path.join(IMAGE_FOLDER, image_name)

        result = engine.predict(image_path)

        base_name = os.path.splitext(image_name)[0]
        pred_path = os.path.join(OUTPUT_FOLDER, base_name + "_prediction.jpg")
        cv2.imwrite(pred_path, result["annotated_image"])

        report_path = os.path.join(OUTPUT_FOLDER, base_name + "_report.txt")
        with open(report_path, "w") as f:
            f.write(f"Image: {image_name}\n")
            f.write(f"Total Regions Detected: {result['total_regions_detected']}\n\n")
            for r in result["regions"]:
                f.write(f"Region {r['region']}\n")
                f.write(f"  Damage Type : {r['damage_type']}\n")
                f.write(f"  Confidence  : {r['confidence']}%\n")
                f.write(f"  Area        : {r['area_percent']}% of image\n")
                if not r["counted"]:
                    f.write("  (below confidence threshold, excluded from severity)\n")
                f.write("\n")
            f.write(f"Damage Coverage : {result['damage_coverage_percent']}%\n")
            f.write(f"Average Score   : {result['average_damage_score']}\n")
            f.write(f"Counted Regions : {result['counted_regions']} of {result['total_regions_detected']}\n")
            f.write(f"Severity Points : {result['severity_points']} / 12\n")
            f.write(f"Severity Level  : {result['severity']}\n")

        print(f"  -> Severity: {result['severity']} ({result['damage_coverage_percent']}% coverage)")

        if result["severity"] == "NO DAMAGE":
            no_damage_count += 1
        else:
            damaged_count += 1

    print()
    print("=" * 50)
    print("All images processed.")
    print(f"Damaged: {damaged_count} | No Damage: {no_damage_count}")
    print(f"Results saved to: {OUTPUT_FOLDER}")
    print("=" * 50)


if __name__ == "__main__":
    main()