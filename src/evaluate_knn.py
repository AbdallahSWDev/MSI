

import numpy as np
from joblib import load
from sklearn.metrics import accuracy_score, classification_report


model = load("models/knn_model.pkl")


X = np.load("features/features.npy")
y = np.load("features/labels.npy")


scaler = model.named_steps["scaler"]
knn = model.named_steps["knn"]


X_scaled = scaler.transform(X)


all_mean_distances = []

for i in range(len(X_scaled)):
    distances, _ = knn.kneighbors([X_scaled[i]])
    all_mean_distances.append(np.mean(distances))

DIST_THRESHOLD = np.percentile(all_mean_distances, 90)

print(f"[INFO] Auto distance threshold set to: {DIST_THRESHOLD:.3f}")


y_true = []
y_pred = []
unknown_count = 0

for i in range(len(X_scaled)):
    distances, _ = knn.kneighbors([X_scaled[i]])
    mean_dist = np.mean(distances)

    if mean_dist > DIST_THRESHOLD:
        pred = 6  
        unknown_count += 1
    else:
        pred = knn.predict([X_scaled[i]])[0]

    y_true.append(y[i])
    y_pred.append(pred)


known_true = [t for t, p in zip(y_true, y_pred) if p != 6]
known_pred = [p for p in y_pred if p != 6]

print("\n================= KNN EVALUATION =================")
print(f"Total samples      : {len(y_true)}")
print(f"Rejected (Unknown) : {unknown_count}")
print(f"Coverage           : {len(known_pred) / len(y_true):.2%}")


if len(known_pred) == 0:
    print("[WARNING] All samples rejected. Increase coverage by lowering threshold.")
else:
    accuracy_known = accuracy_score(known_true, known_pred)
    print(f"Accuracy (Known)   : {accuracy_known:.4f}")

    print("\nClassification Report (0–5):")
    print(classification_report(
        known_true,
        known_pred,
        target_names=[
            "Glass", "Paper", "Cardboard",
            "Plastic", "Metal", "Trash"
        ]
    ))
