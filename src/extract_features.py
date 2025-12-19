import cv2
import numpy as np
import os
from skimage.feature import hog
from imutils import paths

DATASET = "data/augmented"
FEATURE_DIR = "features"

os.makedirs(FEATURE_DIR, exist_ok=True)

features = []
labels = []

label_map = {
    "glass": 0,
    "paper": 1,
    "cardboard": 2,
    "plastic": 3,
    "metal": 4,
    "trash": 5
}

total_images = 0

for class_name, label in label_map.items():
    class_dir = os.path.join(DATASET, class_name)
    image_paths = list(paths.list_images(class_dir))

    print(f"[INFO] Processing class '{class_name}' ({len(image_paths)} images)")

    for i, img_path in enumerate(image_paths):
        img = cv2.imread(img_path)

        if img is None:
            print(f"[WARNING] Skipping unreadable image: {img_path}")
            continue

    
        img = cv2.resize(img, (64, 64))

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        hog_feat = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv],
            [0, 1, 2],
            None,
            [8, 8, 8],
            [0, 180, 0, 256, 0, 256]
        )
        hist = cv2.normalize(hist, hist).flatten()

        feature_vector = np.hstack([hog_feat, hist])

        features.append(feature_vector)
        labels.append(label)

        total_images += 1

        if i % 100 == 0:
            print(f"  -> {i}/{len(image_paths)} images processed")

print(f"[DONE] Total images processed: {total_images}")

np.save(os.path.join(FEATURE_DIR, "features.npy"), features)
np.save(os.path.join(FEATURE_DIR, "labels.npy"), labels)

print("[INFO] Features saved successfully")
