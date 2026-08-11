"""
Visualize only the flagged duplicate-box pairs for manual review.
Draws each box with its index number so you can decide keep/merge/delete.

Run from project root:
    python audit/review_duplicates.py
"""

import os
import cv2
import matplotlib.pyplot as plt

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
OUTPUT_DIR = 'audit/output/duplicate_review'
TARGET_CLASS_ID = 2

# Paste the flagged pairs here (label_file, box_i, box_j, iou)
flagged_pairs = [
    ('labels/train/016c9211b879b1b0c50feb4223b16a78.txt', 2, 4, 0.608),
    ('labels/train/0b9bd4b9c447f0055f5d7039cfd53138.txt', 2, 3, 0.743),
    ('labels/train/0f01559590cdbf8d4b90b15bf8047656.txt', 1, 2, 0.693),
    ('labels/train/1ca5616343a0fa8fbcc19161ce2e7168.txt', 3, 4, 0.877),
    ('labels/train/95f5bf4228e27cd403bcde665e27fe98.txt', 0, 1, 0.620),
    ('labels/train/e5d82162840fa4f7da684878d08d288f.txt', 0, 1, 0.899),
    ('labels/validation/1b488eb7acd619f5953d6159df0589d3.txt', 1, 2, 0.640),
    ('labels/validation/cab3b734b65c0ba5581031799f19be72.txt', 0, 1, 0.761),
    ('labels/validation/d5e28495d9d2ac48de191899f92181b9.txt', 0, 1, 0.622),
    ('labels/test/85787e411da77113b9e5fa96500d1227.txt', 0, 1, 0.666),
    ('labels/test/9bcb1118d67b807faf9ec4cacc756720.txt', 0, 1, 0.767),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

def find_image_file(label_path_rel):
    img_path_rel = label_path_rel.replace('labels', 'images').replace('.txt', '')
    for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
        candidate = os.path.join(BASE_PATH, img_path_rel + ext)
        if os.path.exists(candidate):
            return candidate
    return None

for idx, (label_rel, box_i, box_j, iou_val) in enumerate(flagged_pairs):
    label_path = os.path.join(BASE_PATH, label_rel)
    img_path = find_image_file(label_rel)

    if img_path is None:
        print(f"Could not find image for {label_rel}")
        continue

    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    with open(label_path) as f:
        lines = f.readlines()

    corrosion_boxes = []
    for line in lines:
        parts = line.split()
        cls_id = int(parts[0])
        if cls_id == TARGET_CLASS_ID:
            xc, yc, bw, bh = map(float, parts[1:5])
            x1, y1 = int((xc - bw/2) * w), int((yc - bh/2) * h)
            x2, y2 = int((xc + bw/2) * w), int((yc + bh/2) * h)
            corrosion_boxes.append((x1, y1, x2, y2))

    fig, ax = plt.subplots(figsize=(10, 10))
    for k, (x1, y1, x2, y2) in enumerate(corrosion_boxes):
        color = 'red' if k in (box_i, box_j) else 'gray'
        lw = 3 if k in (box_i, box_j) else 1
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x1, max(y1-5, 10), f"#{k}", color=color, fontsize=10, weight='bold')

    ax.imshow(img)
    ax.set_title(f"{os.path.basename(label_path)}\nPair #{box_i} vs #{box_j}, IoU={iou_val:.3f}", fontsize=10)
    ax.axis('off')

    out_path = os.path.join(OUTPUT_DIR, f"pair_{idx:02d}_iou{iou_val:.2f}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

print(f"\nAll pairs saved to {OUTPUT_DIR}/")
print("Review each — flagged boxes are RED (#{i} and #{j}), other Corrosion boxes in image are GRAY for context.")