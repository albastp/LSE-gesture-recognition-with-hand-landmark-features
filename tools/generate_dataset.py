import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import csv
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, '..', 'models', 'hand_landmarker.task'))
DATASET_PATH = os.path.normpath(os.path.join(BASE_DIR, '..', 'dataset'))
OUTPUT_CSV = os.path.normpath(os.path.join(DATASET_PATH, 'landmarks_lse.csv'))
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)
classes = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))]
with open(OUTPUT_CSV, mode='w', newline='') as f:
    writer = csv.writer(f)
    header = [f"{axis}{i}" for i in range(21) for axis in ['x', 'y', 'z']] + ['letter']
    writer.writerow(header)
    for letter in classes:
        letter_path = os.path.join(DATASET_PATH, letter)
        print(f"Processing letter {letter}...")
        for img_name in os.listdir(letter_path):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            image = cv2.imread(os.path.join(letter_path, img_name))
            if image is None:
                continue
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            results = detector.detect(mp_image)
            if results.hand_landmarks:
                landmarks = results.hand_landmarks[0]
                row = []
                base_x, base_y, base_z = landmarks[0].x, landmarks[0].y, landmarks[0].z
                scale = ((landmarks[9].x - base_x)**2 + (landmarks[9].y - base_y)**2 + (landmarks[9].z - base_z)**2)**0.5
                if scale == 0:
                    scale = 1e-6
                for lm in landmarks:
                    row.extend([(lm.x - base_x)/scale, (lm.y - base_y)/scale, (lm.z - base_z)/scale])
                row.append(letter)
                writer.writerow(row)
print(f"CSV saved to {OUTPUT_CSV}")
