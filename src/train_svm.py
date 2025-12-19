import os
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from joblib import dump


X = np.load("features/features.npy")
y = np.load("features/labels.npy")



X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", probability=True))
])


param_grid = {
    "svm__C": [1, 5, 10, 20],
    "svm__gamma": ["scale", 0.01, 0.001],
    "svm__class_weight": [None, "balanced"]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    n_jobs=-1,
    verbose=2
)

print("[INFO] Training SVM (this may take several minutes)...")
grid.fit(X_train, y_train)



best_model = grid.best_estimator_
y_pred = best_model.predict(X_val)

acc = accuracy_score(y_val, y_pred)
print("[RESULT] Best SVM Params:", grid.best_params_)
print("[RESULT] Validation Accuracy:", acc)


os.makedirs("models", exist_ok=True)
dump(best_model, "models/svm_model.pkl")

print("[INFO] SVM model saved successfully")
