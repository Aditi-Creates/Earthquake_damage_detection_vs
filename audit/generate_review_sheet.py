"""
Generates individual review images for every 'Non structural damage' label file,
plus a CSV where you mark each as keep/remove.

Run from project root: python audit/generate_review_sheet.py
"""
import os
import glob
import csv
import cv2

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = ['train', 'validation', 'test']
TARGET_CLASS_ID = 6  # Non structural damage
OUTPUT_DIR = 'audit/output/non_structural_review'
CSV_PATH = 'audit/output/non_structural_decisions.csv'

os.makedirs(OUTPUT_DIR, exist_ok=True)

def find_image_file(label_file, img_dir, label_dir):
    img_file = label_file.replace(label_dir, img_dir).replace('.txt', '.jpg')
    if os.path.exists(img_file):
        return img_file
    for ext in ['.png', '.jpeg', '.JPG', '.PNG']:
        alt = img_file.rsplit('.', 1)[0] + ext
        if os.path.exists(alt):
            return alt
    return None

rows = []
idx = 0

for split in SPLITS:
    img_dir = os.path.join(BASE_PATH, 'images', split)
    label_dir = os.path.join(BASE_PATH, 'labels', split)

    for label_file in glob.glob(os.path.join(label_dir, '*.txt')):
        with open(label_file) as f:
            lines = f.readlines()

        has_target = any(
            len(line.split()) >= 5 and int(line.split()[0]) == TARGET_CLASS_ID
            for line in lines
        )
        if not has_target:
            continue

        img_file = find_image_file(label_file, img_dir, label_dir)
        if img_file is None:
            continue

        img = cv2.imread(img_file)
        h, w = img.shape[:2]

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            if cls_id != TARGET_CLASS_ID:
                continue
            xc, yc, bw, bh = map(float, parts[1:5])
            x1, y1 = int((xc - bw/2) * w), int((yc - bh/2) * h)
            x2, y2 = int((xc + bw/2) * w), int((yc + bh/2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)

        out_name = f"{idx:03d}_{os.path.basename(label_file).replace('.txt','')}.jpg"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        cv2.imwrite(out_path, img)

        rows.append({
            'index': idx,
            'image_file': out_name,
            'label_file': label_file,
            'decision': ''  # you fill this in: keep / remove
        })
        idx += 1

with open(CSV_PATH, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['index', 'image_file', 'label_file', 'decision'])
    writer.writeheader()
    writer.writerows(rows)

print(f"Generated {idx} review images in: {OUTPUT_DIR}/")
print(f"Decision sheet saved to: {CSV_PATH}")
print("Open the images in order, then fill 'keep' or 'remove' in the decision column.")