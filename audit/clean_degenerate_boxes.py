"""
Remove degenerate (near-zero-size) boxes for a specific class from label files.
Creates backups before modifying anything.

Run from project root:
    python audit/clean_degenerate_boxes.py
"""

import os
import glob
import shutil

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = ['train', 'validation', 'test']
TARGET_CLASS_ID = 2  # Corrosion/Exposed rebar
DEGENERATE_THRESHOLD = 0.005
BACKUP_DIR = 'audit/label_backups'

os.makedirs(BACKUP_DIR, exist_ok=True)

removed_count = 0
files_modified = 0

for split in SPLITS:
    label_dir = os.path.join(BASE_PATH, 'labels', split)
    for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
        with open(label_file) as f:
            lines = f.readlines()

        kept_lines = []
        modified = False
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                kept_lines.append(line)
                continue
            cls_id = int(parts[0])
            bw, bh = float(parts[3]), float(parts[4])
            if cls_id == TARGET_CLASS_ID and (bw < DEGENERATE_THRESHOLD or bh < DEGENERATE_THRESHOLD):
                removed_count += 1
                modified = True
                continue  # skip this line, i.e. remove the box
            kept_lines.append(line)

        if modified:
            # backup original before overwriting
            backup_path = os.path.join(BACKUP_DIR, split, os.path.basename(label_file))
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            shutil.copy2(label_file, backup_path)

            with open(label_file, 'w') as f:
                f.writelines(kept_lines)
            files_modified += 1

print(f"Removed {removed_count} degenerate boxes across {files_modified} files")
print(f"Originals backed up to: {BACKUP_DIR}/")