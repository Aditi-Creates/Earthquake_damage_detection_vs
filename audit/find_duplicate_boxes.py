"""
Detect near-duplicate/overlapping boxes within the same class in the same image.
Flags candidates for manual merge/deletion.

Run from project root:
    python audit/find_duplicate_boxes.py
"""

import os
import glob
from itertools import combinations

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = ['train', 'validation', 'test']
TARGET_CLASS_ID = 2          # Corrosion/Exposed rebar
IOU_DUPLICATE_THRESHOLD = 0.6  # boxes overlapping more than this = likely duplicate
OUTPUT_FILE = 'audit/output/duplicate_boxes_corrosion.txt'

def yolo_to_xyxy(xc, yc, w, h):
    return (xc - w/2, yc - h/2, xc + w/2, yc + h/2)

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

results = []

for split in SPLITS:
    label_dir = os.path.join(BASE_PATH, 'labels', split)
    for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
        with open(label_file) as f:
            lines = f.readlines()

        boxes = []
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id != TARGET_CLASS_ID:
                continue
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append(yolo_to_xyxy(xc, yc, w, h))

        for (i, b1), (j, b2) in combinations(enumerate(boxes), 2):
            score = iou(b1, b2)
            if score > IOU_DUPLICATE_THRESHOLD:
                results.append((label_file, i, j, score))

os.makedirs('audit/output', exist_ok=True)

with open(OUTPUT_FILE, 'w') as f:
    f.write(f"Found {len(results)} duplicate/overlapping box pairs (IoU > {IOU_DUPLICATE_THRESHOLD})\n\n")
    for label_file, i, j, score in results:
        f.write(f"{label_file}: box#{i} <-> box#{j}, IoU={score:.3f}\n")

print(f"Found {len(results)} duplicate box pairs")
print(f"Details saved to {OUTPUT_FILE}")

# Count unique affected files
affected_files = set(r[0] for r in results)
print(f"Affected label files: {len(affected_files)}")