# =====================================================
# Unified Inference Module
# Loads YOLOv8 + EfficientNetB0 ONCE and keeps them in memory.
# Used by both main.py (command-line) and the Flask web app,
# so models are never reloaded per-prediction.
# =====================================================

import os
import json
import cv2
import numpy as np

from ultralytics import YOLO
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =====================================================
# EDIT THESE to match your actual best model run folders
# =====================================================

YOLO_MODEL_PATH = os.path.join(
    BASE_DIR, "reports", "yolo_v2_retrain", "cleaned_640_80ep-3", "weights", "best.pt"
)

EFFNET_RUN = "2026-07-08_08-37-13"  # <-- update to your actual best run
CLASSIFIER_MODEL_PATH = os.path.join(
    BASE_DIR, "reports", "efficientnetb0_reports", EFFNET_RUN, "efficientnetb0_best.keras"
)
CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "reports", "efficientnetb0_reports", EFFNET_RUN, "class_names.json"
)

YOLO_CONFIDENCE = 0.35
MIN_CLASSIFY_CONFIDENCE = 0.40
IMAGE_SIZE = (224, 224)

# Threshold for the whole-image fallback check (see predict() below).
# Random-chance confidence for 7 classes is ~14.3%; a genuinely
# irrelevant image tends to sit close to that, while a real building
# photo (even undamaged) tends to still produce a more confident guess
# toward some class due to shared textures (concrete, walls, etc.).
WHOLE_IMAGE_RELEVANCE_THRESHOLD = 0.30

# =====================================================
# Confidence calibration (temperature scaling)
# Learned via fit_temperature_scaling.py, which found the classifier
# was systematically underconfident (ECE = 0.0592) and fit an optimal
# temperature that reduces ECE to 0.0251. Falls back to T=1.0
# (no correction) if the fitted value hasn't been generated yet.
# =====================================================

TEMPERATURE_CONFIG_PATH = os.path.join(
    BASE_DIR, "reports", "calibration_check", "temperature_scaling.json"
)


def load_temperature():
    try:
        with open(TEMPERATURE_CONFIG_PATH, "r") as f:
            config = json.load(f)
        return config["temperature"]
    except (FileNotFoundError, KeyError):
        return 1.0  # no calibration available yet -- safe no-op fallback


CLASSIFIER_TEMPERATURE = load_temperature()


def apply_temperature_scaling(probs, temperature):
    """
    Rescales an already-softmaxed probability vector by a temperature T,
    using log(p) as an exact stand-in for pre-softmax logits.
    softmax(log(p)/T) is mathematically identical to softmax(z/T) for
    the true logits z, since log(p) recovers z up to a per-sample
    additive constant that cancels exactly inside softmax.
    """
    if temperature == 1.0:
        return probs  # no-op, avoids unnecessary computation
    eps = 1e-12
    pseudo_logits = np.log(probs + eps)
    scaled = pseudo_logits / temperature
    scaled = scaled - np.max(scaled)  # numerical stability
    exp_scaled = np.exp(scaled)
    return exp_scaled / np.sum(exp_scaled)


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


def looks_like_document(image, white_fraction_threshold=0.45):
    """
    Detects photos of printed pages/documents, which can fool the
    whole-image classifier check (e.g. red pen markings on white paper
    can visually resemble a crack pattern). Real structural photos
    almost never have this much uniform bright, low-colour area at
    once, even for plain walls, due to natural lighting variation,
    shadows, and surface texture.

    Returns True if the image is dominated by near-white, low-saturation
    pixels — a strong, simple signal for "this is a page of paper",
    independent of what the damage classifier thinks it sees.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    near_white = (value > 180) & (saturation < 60)
    white_fraction = np.mean(near_white)

    return white_fraction > white_fraction_threshold, float(white_fraction)


class DamageInferenceEngine:
    """
    Loads YOLO + EfficientNetB0 exactly once, on first construction.
    Call .predict(image_path) as many times as needed afterward —
    no reloading happens between calls.
    """

    def __init__(self):
        print("Loading YOLOv8 model...")
        self.yolo_model = YOLO(YOLO_MODEL_PATH)
        print("YOLOv8 loaded.")

        print("Loading EfficientNetB0 classifier...")
        self.classifier = load_model(CLASSIFIER_MODEL_PATH, compile=False)
        print("EfficientNetB0 loaded.")

        with open(CLASS_NAMES_PATH, "r") as f:
            self.class_names = json.load(f)
        print(f"Class order loaded: {self.class_names}")

    def _classify_whole_image(self, image):
        """
        Runs the classifier on the entire (uncropped) image. Used only
        as a fallback signal when YOLO detects zero regions, to help
        distinguish a genuinely clean/undamaged building photo from an
        image that isn't a structural photo at all.
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, IMAGE_SIZE)
        rgb = img_to_array(rgb)
        rgb = preprocess_input(rgb)
        batch = np.expand_dims(rgb, axis=0)
        prediction = self.classifier.predict(batch, verbose=0)
        prediction = apply_temperature_scaling(prediction[0], CLASSIFIER_TEMPERATURE)
        top_confidence = float(np.max(prediction))
        return top_confidence

    def predict(self, image_path):
        """
        Runs the full detect -> classify -> assess pipeline on a single
        image. Returns a dict with the annotated image (numpy array,
        BGR) and a structured report.
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")

        output_image = image.copy()
        image_height, image_width = image.shape[:2]
        image_area = image_height * image_width

        results = self.yolo_model.predict(
            source=image, conf=YOLO_CONFIDENCE, save=False, verbose=False
        )
        boxes = results[0].boxes

        crop_images, crop_locations = [], []
        total_damage_area = 0
        processed_images = []

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(image_width, int(x2)), min(image_height, int(y2))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_locations.append((x1, y1, x2, y2))
            crop_images.append(crop)
            total_damage_area += (x2 - x1) * (y2 - y1)

        for crop in crop_images:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, IMAGE_SIZE)
            rgb = img_to_array(rgb)
            rgb = preprocess_input(rgb)
            processed_images.append(rgb)

        regions = []
        damage_scores = []
        counted_confidences = []
        counted_region_count = 0

        for i, crop in enumerate(processed_images):
            crop_batch = np.expand_dims(crop, axis=0)
            prediction = self.classifier.predict(crop_batch, verbose=0)
            prediction = apply_temperature_scaling(prediction[0], CLASSIFIER_TEMPERATURE)
            prediction = np.expand_dims(prediction, axis=0)
            class_index = np.argmax(prediction)
            confidence = float(np.max(prediction))
            damage_name = self.class_names[class_index]

            x1, y1, x2, y2 = crop_locations[i]
            region_area = (x2 - x1) * (y2 - y1)
            region_area_fraction = region_area / image_area if image_area > 0 else 0

            counted = confidence >= MIN_CLASSIFY_CONFIDENCE
            if counted:
                weight = DAMAGE_WEIGHTS.get(damage_name, 1)
                boost = area_boost(region_area_fraction)
                damage_scores.append(weight * confidence * boost)
                counted_confidences.append(confidence)
                counted_region_count += 1
                box_color = (0, 255, 0)
            else:
                box_color = (0, 165, 255)

            cv2.rectangle(output_image, (x1, y1), (x2, y2), box_color, 2)
            label = f"{damage_name} ({confidence*100:.1f}%)"
            cv2.putText(output_image, label, (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

            regions.append({
                "region": i + 1,
                "damage_type": damage_name,
                "confidence": round(confidence * 100, 2),
                "area_percent": round(region_area_fraction * 100, 2),
                "counted": counted,
                "bbox_percent": {
                    "left": round((x1 / image_width) * 100, 3) if image_width > 0 else 0,
                    "top": round((y1 / image_height) * 100, 3) if image_height > 0 else 0,
                    "width": round(((x2 - x1) / image_width) * 100, 3) if image_width > 0 else 0,
                    "height": round(((y2 - y1) / image_height) * 100, 3) if image_height > 0 else 0
                }
            })

        damage_percentage = (total_damage_area / image_area) * 100 if image_area > 0 else 0
        average_damage_score = np.mean(damage_scores) if damage_scores else 0
        average_confidence = np.mean(counted_confidences) if counted_confidences else 0
        number_of_regions = counted_region_count

        severity, total_points = self._estimate_severity(
            damage_percentage, average_damage_score, number_of_regions
        )

        # =====================================================
        # Reliability check — heuristic, not a true out-of-distribution
        # detector.
        #
        # Zero detections is ambiguous on its own: it could mean a
        # genuinely clean/undamaged building, OR an image that isn't a
        # structural photo at all (YOLO simply found nothing box-worthy
        # in either case). To tell these apart, the classifier is run
        # on the WHOLE image as a fallback signal: a real building photo
        # tends to still produce a moderately confident guess toward
        # some damage-adjacent texture (concrete, walls, etc.), while a
        # genuinely unrelated image tends to produce a low, uncertain
        # guess close to random chance (~14% for 7 classes).
        #
        # The "possibly irrelevant" warning is also raised for a second,
        # narrower pattern: weak, low-confidence YOLO detections covering
        # very little of the image, which can happen when YOLO fires a
        # false-positive box on an unrelated texture.
        # =====================================================

        reliability_warning = None

        if number_of_regions == 0:
            is_document, white_fraction = looks_like_document(image)

            if is_document:
                reliability_warning = {
                    "reason": "likely_irrelevant",
                    "message": (
                        f"No damage regions were detected, and this image is "
                        f"dominated by uniform bright, low-colour area "
                        f"({white_fraction*100:.0f}% of the image) — a pattern "
                        f"consistent with a photographed document or printed page "
                        f"rather than a structural photo. Please verify the image "
                        f"shows a building or structure."
                    )
                }
            else:
                whole_image_confidence = self._classify_whole_image(image)

                if whole_image_confidence < WHOLE_IMAGE_RELEVANCE_THRESHOLD:
                    reliability_warning = {
                        "reason": "likely_irrelevant",
                        "message": (
                            f"No damage regions were detected, and the image as a whole "
                            f"does not closely resemble any trained damage category "
                            f"(highest match: {whole_image_confidence*100:.1f}%, close to "
                            f"the {100/7:.0f}% expected from random chance across 7 classes). "
                            f"This pattern is more consistent with an image that isn't a "
                            f"structural damage photo than with a genuinely undamaged "
                            f"building. Please verify the image shows a building or structure."
                        )
                    }
                else:
                    reliability_warning = {
                        "reason": "no_damage_confirmed",
                        "message": (
                            f"No regions matching a trained damage pattern were detected, "
                            f"and the image content is consistent with a structural photo "
                            f"(highest match: {whole_image_confidence*100:.1f}%). This is "
                            f"the expected result for a structurally sound building photo "
                            f"with no visible damage."
                        )
                    }
        elif average_confidence < 0.50 and damage_percentage < 3.0:
            reliability_warning = {
                "reason": "low_confidence_low_coverage",
                "message": (
                    f"Detected regions have low average classification confidence "
                    f"({average_confidence*100:.1f}%) and cover only "
                    f"{damage_percentage:.1f}% of the image. This pattern can occur "
                    f"when an image does not depict genuine structural damage — for "
                    f"example, unrelated textures being misclassified. Treat this "
                    f"result with caution and verify the image shows a building or "
                    f"structure."
                )
            }

        severity_color = (0, 0, 255) if severity in ("HIGH DAMAGE", "SEVERE DAMAGE") else (0, 140, 255)
        cv2.putText(output_image, f"Severity: {severity}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, severity_color, 3)

        return {
            "annotated_image": output_image,
            "regions": regions,
            "damage_coverage_percent": round(damage_percentage, 2),
            "average_damage_score": round(float(average_damage_score), 2),
            "counted_regions": number_of_regions,
            "total_regions_detected": len(processed_images),
            "severity": severity,
            "severity_points": total_points,
            "reliability_warning": reliability_warning
        }

    @staticmethod
    def _estimate_severity(damage_percentage, average_damage_score, number_of_regions):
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


# =====================================================
# Singleton pattern: the engine is created ONCE per process.
# Flask will import `engine` from this module and reuse it
# across every request, instead of recreating it per-request.
# =====================================================

engine = None

def get_engine():
    global engine
    if engine is None:
        engine = DamageInferenceEngine()
    return engine