"""
Restore original label files from backup (undoes the earlier deletion).
Run from project root: python audit/restore_backups.py
"""
import os
import shutil

BASE_PATH = 'E:/Earthquake_vs/dataset/yolo_split'
BACKUP_DIR = 'audit/label_backups'

restored = 0
for split in ['train', 'validation', 'test']:
    backup_split_dir = os.path.join(BACKUP_DIR, split)
    if not os.path.isdir(backup_split_dir):
        print(f"No backup folder for split: {split}")
        continue
    files = os.listdir(backup_split_dir)
    for fname in files:
        src = os.path.join(backup_split_dir, fname)
        dst = os.path.join(BASE_PATH, 'labels', split, fname)
        shutil.copy2(src, dst)
        restored += 1
    print(f"Restored {len(files)} files for split: {split}")

print(f"\nTotal restored: {restored} label files.")
print("Your original dataset is now back to its pre-cleanup state.")