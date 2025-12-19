import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from joblib import dump


X = np.load("features/features.npy")
y = np.load("features/labels.npy")

# NOTE:

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])


param_grid = {
    "knn__n_neighbors": [3, 5, 7, 9],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    n_jobs=-1,
    verbose=1
)

print("[INFO] Training KNN...")
grid.fit(X_train, y_train)


best_model = grid.best_estimator_
y_pred = best_model.predict(X_val)

acc = accuracy_score(y_val, y_pred)
print("[RESULT] Best KNN Params:", grid.best_params_)
print("[RESULT] Validation Accuracy:", acc)



os.makedirs("models", exist_ok=True)
dump(best_model, "models/knn_model.pkl")

print("[INFO] KNN model saved successfully")
