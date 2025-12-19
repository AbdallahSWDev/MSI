import numpy as np
from joblib import load
from sklearn.metrics import accuracy_score, classification_report


model = load("models/svm_model.pkl")

X = np.load("features/features.npy")
y = np.load("features/labels.npy")

CONF_THRESHOLD = 0.6

y_true = []
y_pred = []

for i in range(len(X)):
    probs = model.predict_proba([X[i]])[0]
    max_prob = np.max(probs)

    if max_prob < CONF_THRESHOLD:
        pred = 6  
    else:
        pred = np.argmax(probs)

    y_pred.append(pred)
    y_true.append(y[i])

print("Accuracy (known classes only):",
      accuracy_score(
          [t for t, p in zip(y_true, y_pred) if p != 6],
          [p for p in y_pred if p != 6]
      ))

print("\nClassification Report (0–5):")
print(classification_report(
    y_true,
    [p if p != 6 else -1 for p in y_pred],
    labels=[0,1,2,3,4,5]
))
