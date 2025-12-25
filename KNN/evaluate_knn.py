import os
import cv2
import numpy as np
import pickle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths
TEST_DIR = "dataset/Testing"
CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]

# Load model
print("Loading model...")
with open("knn_model.pkl", "rb") as f:
    knn, scaler = pickle.load(f)

# Feature extractor
def extract_features(img):
    img = cv2.resize(img, (128, 128))
    return img.flatten()

# Prepare test data
X_test = []
y_test = []

print("Extracting test features...")

for label, category in enumerate(CATEGORIES):
    folder = os.path.join(TEST_DIR, category)

    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)

        if img is None:
            continue  # Skip unreadable files

        features = extract_features(img)
        X_test.append(features)
        y_test.append(label)

X_test = np.array(X_test)
y_test = np.array(y_test)

print("Total test samples:", len(X_test))

# Scale test data
X_test_scaled = scaler.transform(X_test)

# Predict
print("Evaluating model...")
y_pred = knn.predict(X_test_scaled)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {accuracy:.4f}")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
