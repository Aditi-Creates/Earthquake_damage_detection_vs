"""
Full dataset audit: visualize ALL classes to check for labeling errors
before retraining YOLO. Saves per-class image grids + a summary report.

Run from project root (E:\Earthquake_vs):
    python audit/audit_all_classes.py
"""

import os
import glob
import yaml
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict

# ---- Confirmed paths for this project ----
DATA_YAML = 'E:/Earthquake_vs/yolo/data.yaml'
BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = {
    'train': ('images/train', 'labels/train'),
    'validation': ('images/validation', 'labels/validation'),
    'test': ('images/test', 'labels/test'),
}
OUTPUT_DIR = 'audit/output'
IMAGES_PER_CLASS = 12          # how many example images to visualize per class
DEGENERATE_THRESHOLD = 0.005   # box width/height below this = likely annotation error
# --------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(DATA_YAML) as f:
    data_cfg = yaml.safe_load(f)

names = data_cfg['names']
if isinstance(names, list):
    names = {i: n for i, n in enumerate(names)}

print(f"Classes: {names}\n")

def safe_name(name):
    """Sanitize class name for use as a folder/file name."""
    return name.replace('/', '_').replace(' ', '_')

def find_image_file(label_file, img_dir, label_dir):
    img_file = label_file.replace(label_dir, img_dir).replace('.txt', '.jpg')
    if os.path.exists(img_file):
        return img_file
    for ext in ['.png', '.jpeg', '.JPG', '.PNG', '.JPEG']:
        alt = img_file.rsplit('.', 1)[0] + ext
        if os.path.exists(alt):
            return alt
    return None

# ---- Pass 1: scan every split, collect per-class stats ----
class_images = defaultdict(list)       # cls_id -> list of (label_file, img_dir, label_dir, split_name)
degenerate_boxes = defaultdict(list)   # cls_id -> list of (file, w, h)
class_instance_count = defaultdict(int)
total_images_scanned = 0

for split_name, (img_rel, label_rel) in SPLITS.items():
    img_dir = os.path.join(BASE_PATH, img_rel)
    label_dir = os.path.join(BASE_PATH, label_rel)

    if not os.path.isdir(label_dir):
        print(f"Skipping missing split: {label_dir}")
        continue

    label_files = glob.glob(os.path.join(label_dir, '*.txt'))
    total_images_scanned += len(label_files)
    print(f"Split '{split_name}': found {len(label_files)} label files in {label_dir}")

    for label_file in label_files:
        with open(label_file) as f:
            lines = f.readlines()

        classes_in_image = set()
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            bw, bh = float(parts[3]), float(parts[4])
            class_instance_count[cls_id] += 1
            classes_in_image.add(cls_id)
            if bw < DEGENERATE_THRESHOLD or bh < DEGENERATE_THRESHOLD:
                degenerate_boxes[cls_id].append((label_file, bw, bh))

        for cls_id in classes_in_image:
            class_images[cls_id].append((label_file, img_dir, label_dir, split_name))

# ---- Print summary ----
print(f"\nTotal label files scanned across all splits: {total_images_scanned}\n")
print(f"{'Class':<30}{'Instances':<12}{'Images':<10}{'Degenerate boxes':<18}")
print("-" * 70)
for cls_id in sorted(names.keys()):
    cls_name = names[cls_id]
    print(f"{cls_name:<30}{class_instance_count[cls_id]:<12}"
          f"{len(class_images[cls_id]):<10}{len(degenerate_boxes[cls_id]):<18}")

# Save summary to file too
with open(os.path.join(OUTPUT_DIR, 'audit_summary.txt'), 'w') as f:
    f.write(f"Total label files scanned: {total_images_scanned}\n\n")
    f.write(f"{'Class':<30}{'Instances':<12}{'Images':<10}{'Degenerate boxes':<18}\n")
    f.write("-" * 70 + "\n")
    for cls_id in sorted(names.keys()):
        cls_name = names[cls_id]
        f.write(f"{cls_name:<30}{class_instance_count[cls_id]:<12}"
                f"{len(class_images[cls_id]):<10}{len(degenerate_boxes[cls_id]):<18}\n")
    for cls_id in sorted(names.keys()):
        if degenerate_boxes[cls_id]:
            f.write(f"\nDegenerate boxes for '{names[cls_id]}':\n")
            for lf, bw, bh in degenerate_boxes[cls_id][:20]:
                f.write(f"  {lf}: width={bw:.4f}, height={bh:.4f}\n")

print(f"\nSummary saved to {os.path.join(OUTPUT_DIR, 'audit_summary.txt')}")

# ---- Pass 2: visualize sample images per class ----
def visualize_class(cls_id):
    cls_name = names[cls_id]
    entries = class_images[cls_id][:IMAGES_PER_CLASS]
    if not entries:
        print(f"No images found for class '{cls_name}', skipping visualization.")
        return

    n = len(entries)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flat

    for ax, (label_file, img_dir, label_dir, split_name) in zip(axes, entries):
        img_file = find_image_file(label_file, img_dir, label_dir)
        if img_file is None:
            ax.set_title(f"MISSING IMAGE\n{os.path.basename(label_file)}", fontsize=8, color='red')
            ax.axis('off')
            continue

        img = cv2.imread(img_file)
        if img is None:
            ax.set_title(f"UNREADABLE\n{os.path.basename(img_file)}", fontsize=8, color='red')
            ax.axis('off')
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        with open(label_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                box_cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
                color = (255, 0, 0) if box_cls_id == cls_id else (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                label_text = names.get(box_cls_id, str(box_cls_id))
                cv2.putText(img, label_text, (x1, max(y1 - 5, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        ax.imshow(img)
        ax.set_title(f"[{split_name}] {os.path.basename(label_file)}", fontsize=7)
        ax.axis('off')

    for ax in list(axes)[n:]:
        ax.axis('off')

    plt.suptitle(f"Class: {cls_name} (id={cls_id})", fontsize=14)
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f'class_{cls_id}_{safe_name(cls_name)}.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")

for cls_id in sorted(names.keys()):
    visualize_class(cls_id)

print(f"\nDone. Check all images and audit_summary.txt in: {OUTPUT_DIR}/")