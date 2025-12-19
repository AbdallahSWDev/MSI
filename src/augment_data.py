import cv2
import os
import numpy as np
from imutils import paths

INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/augmented"
TARGET_COUNT = 500

os.makedirs(OUTPUT_DIR, exist_ok=True)

def augment(image):
    augmented = []

    augmented.append(image)

    
    augmented.append(cv2.flip(image, 1))

    
    for angle in [-10, 10]:
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        augmented.append(cv2.warpAffine(image, M, (w, h)))


    scaled = cv2.resize(image, None, fx=0.9, fy=0.9)
    scaled = cv2.resize(scaled, (image.shape[1], image.shape[0]))
    augmented.append(scaled)

   
    brighter = cv2.convertScaleAbs(image, alpha=1.15, beta=15)
    augmented.append(brighter)

   
    noise = np.random.normal(0, 5, image.shape).astype(np.uint8)
    augmented.append(cv2.add(image, noise))

    return augmented


for class_name in os.listdir(INPUT_DIR):
    class_path = os.path.join(INPUT_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    out_path = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(out_path, exist_ok=True)

    images = list(paths.list_images(class_path))
    count = 0

    print(f"[INFO] Processing class: {class_name}")

    while count < TARGET_COUNT:
        for img_path in images:
            img = cv2.imread(img_path)
            if img is None:
                continue

            for aug in augment(img):
                cv2.imwrite(os.path.join(out_path, f"{count}.jpg"), aug)
                count += 1
                if count >= TARGET_COUNT:
                    break

    print(f"[DONE] {class_name}: {count} images")
