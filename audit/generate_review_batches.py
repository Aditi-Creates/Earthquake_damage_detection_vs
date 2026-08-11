"""
Generates contact-sheet grids (12 images per sheet) of all 'Non structural damage'
labeled images, for visual batch review.

Run from project root: python audit/generate_review_batches.py
"""
import os
import glob
import cv2
import matplotlib.pyplot as plt

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
SPLITS = ['train', 'validation', 'test']
TARGET_CLASS_ID = 6  # Non structural damage
OUTPUT_DIR = 'audit/output/non_structural_batches'
IMAGES_PER_BATCH = 12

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

# Collect all matching label files with their image + split info
entries = []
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
        if has_target:
            entries.append((label_file, img_dir, label_dir, split))

print(f"Total images with Non-structural damage: {len(entries)}")

def render_batch(batch_entries, batch_idx):
    n = len(batch_entries)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
    axes = axes.flat if n > 1 else [axes]

    for ax, (label_file, img_dir, label_dir, split) in zip(axes, batch_entries):
        img_file = find_image_file(label_file, img_dir, label_dir)
        if img_file is None:
            ax.axis('off')
            continue
        img = cv2.imread(img_file)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        with open(label_file) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                if cls_id != TARGET_CLASS_ID:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                x1, y1 = int((xc-bw/2)*w), int((yc-bh/2)*h)
                x2, y2 = int((xc+bw/2)*w), int((yc+bh/2)*h)
                cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 3)

        ax.imshow(img)
        # Show the global index number so you/I can reference it later
        global_idx = entries.index((label_file, img_dir, label_dir, split))
        ax.set_title(f"#{global_idx} [{split}]\n{os.path.basename(label_file)}", fontsize=8)
        ax.axis('off')

    for ax in list(axes)[n:]:
        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f'batch_{batch_idx:02d}.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")

for i in range(0, len(entries), IMAGES_PER_BATCH):
    batch = entries[i:i+IMAGES_PER_BATCH]
    render_batch(batch, i // IMAGES_PER_BATCH)

print(f"\nDone. {(len(entries)+IMAGES_PER_BATCH-1)//IMAGES_PER_BATCH} batches saved to {OUTPUT_DIR}/")