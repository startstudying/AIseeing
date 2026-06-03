import os
import random
import shutil
from pathlib import Path

# Paths
SCB_ROOT = Path('/root/AIseeing/data/scbehavior/SCBehavior_YOLO')
PSEUDO_ROOT = Path('/root/AIseeing/data/eduaction_pseudo')
MERGED_ROOT = Path('/root/AIseeing/data/merged_dataset')

# Clean and create merged structure
if MERGED_ROOT.exists():
    shutil.rmtree(MERGED_ROOT)
MERGED_ROOT.mkdir(parents=True)
(MERGED_ROOT / 'images' / 'train').mkdir(parents=True)
(MERGED_ROOT / 'images' / 'val').mkdir(parents=True)
(MERGED_ROOT / 'labels' / 'train').mkdir(parents=True)
(MERGED_ROOT / 'labels' / 'val').mkdir(parents=True)

# Copy SCBehavior train data
scb_train_imgs = list((SCB_ROOT / 'images' / 'train').glob('*.jpg'))
scb_val_imgs = list((SCB_ROOT / 'images' / 'val').glob('*.jpg'))

print(f'SCBehavior train: {len(scb_train_imgs)}, val: {len(scb_val_imgs)}')

for img in scb_train_imgs:
    shutil.copy2(img, MERGED_ROOT / 'images' / 'train' / img.name)
    lbl = SCB_ROOT / 'labels' / 'train' / f'{img.stem}.txt'
    if lbl.exists():
        shutil.copy2(lbl, MERGED_ROOT / 'labels' / 'train' / lbl.name)

for img in scb_val_imgs:
    shutil.copy2(img, MERGED_ROOT / 'images' / 'val' / img.name)
    lbl = SCB_ROOT / 'labels' / 'val' / f'{img.stem}.txt'
    if lbl.exists():
        shutil.copy2(lbl, MERGED_ROOT / 'labels' / 'val' / lbl.name)

# Split pseudo-labeled data: 80% train, 20% val
pseudo_imgs = list((PSEUDO_ROOT / 'images').glob('*.jpg'))
random.seed(42)
random.shuffle(pseudo_imgs)

split_idx = int(len(pseudo_imgs) * 0.8)
pseudo_train = pseudo_imgs[:split_idx]
pseudo_val = pseudo_imgs[split_idx:]

print(f'Pseudo-labeled: {len(pseudo_imgs)} total, {len(pseudo_train)} train, {len(pseudo_val)} val')

nonempty_train = 0
nonempty_val = 0

for img in pseudo_train:
    shutil.copy2(img, MERGED_ROOT / 'images' / 'train' / img.name)
    lbl = PSEUDO_ROOT / 'labels' / f'{img.stem}.txt'
    if lbl.exists():
        shutil.copy2(lbl, MERGED_ROOT / 'labels' / 'train' / lbl.name)
        if lbl.stat().st_size > 0:
            nonempty_train += 1

for img in pseudo_val:
    shutil.copy2(img, MERGED_ROOT / 'images' / 'val' / img.name)
    lbl = PSEUDO_ROOT / 'labels' / f'{img.stem}.txt'
    if lbl.exists():
        shutil.copy2(lbl, MERGED_ROOT / 'labels' / 'val' / lbl.name)
        if lbl.stat().st_size > 0:
            nonempty_val += 1

train_imgs = list((MERGED_ROOT / 'images' / 'train').glob('*.jpg'))
val_imgs = list((MERGED_ROOT / 'images' / 'val').glob('*.jpg'))

print(f'Merged dataset: {len(train_imgs)} train, {len(val_imgs)} val')
print(f'Pseudo with detections: {nonempty_train} train, {nonempty_val} val')
print('Done!')
