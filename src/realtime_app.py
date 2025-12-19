import cv2
import numpy as np
from joblib import load
from skimage.feature import hog

model = load("models/svm_model.pkl")

CLASS_NAMES = {
    0: "Glass",
    1: "Paper",
    2: "Cardboard",
    3: "Plastic",
    4: "Metal",
    5: "Trash",
    6: "Unknown"
}

CONF_THRESHOLD = 0.75  # Reject predictions below 0.75 confidence

def extract_feature(img):
    img = cv2.resize(img, (64, 64))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feat = hog(
        gray, orientations=9, pixels_per_cell=(8,8),
        cells_per_block=(2,2), block_norm="L2-Hys",
        feature_vector=True
    )
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1,2], None, [8,8,8], [0,180,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return np.hstack([hog_feat, hist])

cap = cv2.VideoCapture(0)
print("[INFO] Press 's' to classify current frame, 'q' to quit")

last_label = None
last_prob = None
frame_count = 0
prob_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display_frame = frame.copy()
    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        feature = extract_feature(frame)
        probs = model.predict_proba([feature])[0]
        prob_buffer.append(probs)
        frame_count += 1

        # Average over last 3 frames for more stability
        if frame_count >= 3:
            avg_probs = np.mean(prob_buffer[-3:], axis=0)
            max_prob = np.max(avg_probs)
            last_label = np.argmax(avg_probs) if max_prob >= CONF_THRESHOLD else 6
            last_prob = max_prob
            frame_count = 0

    if last_label is not None:
        text = f"{CLASS_NAMES[last_label]} ({last_prob:.2f})"
        cv2.putText(display_frame, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Material Stream Identification (SVM)", display_frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
