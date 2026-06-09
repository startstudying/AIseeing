import os
import cv2
from pathlib import Path
from ultralytics import YOLO

EDU_ROOT = Path('/root/AIseeing/data/eduaction')
PSEUDO_ROOT = Path('/root/AIseeing/data/eduaction_pseudo')
MODEL_PATH = '/root/AIseeing/runs/train/classroom_test/weights/best.pt'
CONF_THRESH = 0.25

CATEGORY_MAP = {
    'writing': 'write',
    'drinking': 'discuss',
    'lecture': 'read',
    'play_phone': 'discuss',
    'sleeping': 'discuss',
    'talking': 'discuss',
    'watch_computer': 'read',
}

CLASS_NAMES = ['read', 'write', 'lookup', 'raise_hand', 'turn_head', 'stand', 'discuss']
CLASS_IDS = {name: i for i, name in enumerate(CLASS_NAMES)}

model = YOLO(MODEL_PATH)
PSEUDO_ROOT.mkdir(parents=True, exist_ok=True)
(PSEUDO_ROOT / 'images').mkdir(exist_ok=True)
(PSEUDO_ROOT / 'labels').mkdir(exist_ok=True)

video_files = list(EDU_ROOT.rglob('*.mp4'))
print(f'Found {len(video_files)} videos')

frame_count = 0
labeled_count = 0

for video_path in video_files:
    category = video_path.parent.name
    mapped_class = CATEGORY_MAP.get(category, 'discuss')
    target_class_id = CLASS_IDS[mapped_class]
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_interval = int(fps) if fps > 0 else 30
    
    frame_idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_interval == 0:
            img_name = f"{video_path.stem}_{frame_idx:06d}.jpg"
            img_path = PSEUDO_ROOT / 'images' / img_name
            cv2.imwrite(str(img_path), frame)
            
            results = model(img_path, conf=CONF_THRESH, verbose=False)
            
            h, w = frame.shape[:2]
            labels = []
            has_detection = False
            
            for r in results:
                if r.boxes is not None and len(r.boxes) > 0:
                    for box in r.boxes:
                        conf = float(box.conf.item())
                        if conf < CONF_THRESH:
                            continue
                        cls_id = int(box.cls.item())
                        xyxy = box.xyxy.squeeze().tolist()
                        if isinstance(xyxy, float):
                            continue
                        
                        x1, y1, x2, y2 = xyxy
                        x_center = ((x1 + x2) / 2) / w
                        y_center = ((y1 + y2) / 2) / h
                        bw = (x2 - x1) / w
                        bh = (y2 - y1) / h
                        
                        x_center = max(0, min(1, x_center))
                        y_center = max(0, min(1, y_center))
                        bw = max(0, min(1, bw))
                        bh = max(0, min(1, bh))
                        
                        labels.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}")
                        has_detection = True
            
            label_path = PSEUDO_ROOT / 'labels' / f"{img_name[:-4]}.txt"
            if has_detection:
                label_path.write_text(chr(10).join(labels) + chr(10), encoding='utf-8')
                labeled_count += 1
            else:
                label_path.write_text('', encoding='utf-8')
            
            saved += 1
            frame_count += 1
        
        frame_idx += 1
    
    cap.release()
    print(f'  {video_path.name}: {saved} frames, mapped to {mapped_class}')

print(f'Total frames: {frame_count}, With detections: {labeled_count}')
