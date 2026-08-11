# AI-Based Earthquake Damage Detection and Severity Assessment System

An end-to-end computer vision pipeline that detects structural earthquake damage in building photographs, classifies the damage into seven categories, and estimates an overall severity level — built as a decision-support tool for rapid post-earthquake triage, not a replacement for certified structural inspection.

A Minor Project by the Department of Software and IT Engineering, Everest Engineering College.

## Overview

After an earthquake, manual building-by-building inspection is slow and puts inspectors at risk in unstable structures. This project automates the first pass: given a photograph, the system detects damaged regions, classifies the type of damage present, and produces an interpretable severity score — helping responders prioritize which buildings need urgent expert attention first.

The pipeline runs in three stages:

```
Building Photo → YOLOv8 (Detection) → CNN Classifier (Damage Type) → Rule-Based Severity Estimator
                                                                              ↓
                                                        Annotated image + severity report
```

## Key Results

| Component | Metric | Result |
|---|---|---|
| Detection (YOLOv8s, retrained) | mAP@0.5 | 0.230 (+19% over baseline) |
| Classification (EfficientNetB0, selected) | Validation accuracy | 65.51% (best generalization: 1.79pt train/val gap) |
| Confidence calibration | ECE | 0.0592 → 0.0251 (−57.6%, via temperature scaling) |
| Classifier agreement (MobileNetV2 vs EfficientNetB0) | End-to-end test | 87.5% (7/8 test images) |

Two configurations were tested and deliberately **not** adopted after honest evaluation: a balanced-data oversampling approach (reduced accuracy) and an ensemble of both classifiers (didn't reconcile disagreements, just deferred to the more confident model). Both are documented in the project report with the reasoning behind each decision.

## Damage Categories

Crack · Spalling · Corrosion/Exposed Rebar · Leaching · Debris · Other Damage/Mechanism · Non-Structural Damage

## Severity Levels

No Damage · Low Damage · Moderate Damage · High Damage · Severe Damage — computed from a transparent, rule-based formula combining damage coverage, per-region severity scores, and region count, rather than a black-box model.

## Web Application

A full Flask web application demonstrates the pipeline as a usable tool:

- User accounts with signup, login, and self-service password recovery
- Drag-and-drop image upload with live preview
- Annotated results with an animated severity gauge and hover-to-highlight region overlay
- Per-user prediction history
- Admin panel for managing all predictions
- Automatic reliability warnings for likely-irrelevant or non-structural images
- Light/dark theme

## Tech Stack

- **Detection**: YOLOv8 (Ultralytics, PyTorch)
- **Classification**: MobileNetV2 and EfficientNetB0 (TensorFlow/Keras), compared and evaluated
- **Web App**: Flask, SQLite
- **Training**: class-balanced focal loss, staged fine-tuning, temperature-scaled confidence calibration

## Project Structure

```
├── app.py                   # Flask application entry point
├── inference.py              # Unified detection → classification → severity engine
├── database.py               # SQLite data access layer
├── main.py                   # Command-line batch prediction runner
├── ensemble_test.py           # Ensemble evaluation experiment
├── fit_temperature_scaling.py # Confidence calibration fitting
├── templates/                 # Flask HTML templates
├── static/                    # CSS, uploaded/output images (gitignored)
├── models/                    # Model architecture definitions
├── preprocessing/             # Dataset preparation (XML→YOLO conversion, cropping, CLAHE)
├── training/                  # Classifier training scripts (per stage/backbone)
├── yolo/                      # YOLO training/evaluation scripts and config
├── audit/                     # Dataset auditing and label-cleaning scripts
├── augmentation/              # Class-balancing experiment
├── evaluation/                # Calibration and classifier evaluation scripts
├── prediction/                # Standalone prediction scripts
├── dataset/                   # Training data (gitignored — not included in repo)
└── reports/                   # Training run outputs, weights (gitignored)
```

> **Note**: `dataset/`, `reports/`, `saved_models/`, `MN_history/`, `prediction_reports/`, `results/`, and `runs/` are excluded from this repository via `.gitignore` (raw data and large trained model files). See [Setup](#setup) below for how to prepare these locally.

## Setup

### 1. Clone and create a virtual environment
```bash
git clone https://github.com/Aditi-Creates/Earthquake_damage_detection_vs.git
cd Earthquake_damage_detection_vs
python -m venv myenv
source myenv/Scripts/activate    # Windows Git Bash
# or: myenv\Scripts\activate.bat  # Windows CMD
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your trained models
This repo does not include trained model weights (too large for git). Place your trained models at:
```
reports/yolo_v2_retrain/cleaned_640_80ep-3/weights/best.pt
reports/efficientnetb0_reports/<your_run>/efficientnetb0_best.keras
reports/efficientnetb0_reports/<your_run>/class_names.json
```
Update the paths in `inference.py` if your run folder names differ.

### 4. Run the web app
```bash
python app.py
```
Then open `http://localhost:5000` in your browser.

**Default admin login** (change before any real deployment): username `admin`, password `admin123`, set via `ADMIN_USERNAME`/`ADMIN_PASSWORD` environment variables.

### 5. Or run batch predictions via command line
```bash
python main.py
```
Processes every image in `sample_images/` and saves reports to `prediction_reports/`.

## Training Your Own Models

```bash
# YOLO detection
python yolo/train_yolo.py

# Classifiers
python training/train_classifier_effb0.py
python training/train_classifier_mb_2.py

# Confidence calibration (after classifier training)
python fit_temperature_scaling.py
```

## Team

- Aditi Chand
- Neha Pal
- Netra Kumari Sharma
- Rejina Roka

Department of Software and IT Engineering, Everest Engineering College

## Disclaimer

This system is a decision-support and triage tool. It is not a certified structural safety assessment and does not replace evaluation by a licensed structural engineer.
