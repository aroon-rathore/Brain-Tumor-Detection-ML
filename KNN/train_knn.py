import os
import cv2
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths
TRAIN_DIR = "dataset/Training"

# Classes
CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]

# Feature Extractor Function
def extract_features(img):
    img = cv2.resize(img, (128, 128))
    
    # Flatten pixel values (simple feature)
    flat = img.flatten()
    return flat

# Prepare data
X = []
y = []

print("Extracting features...")

for label, category in enumerate(CATEGORIES):
    folder = os.path.join(TRAIN_DIR, category)
    
    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
        
        features = extract_features(img)
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# Normalize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KNN Model
print("Training KNN model...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_scaled, y)

# Save model + scaler
with open("knn_model.pkl", "wb") as f:
    pickle.dump((knn, scaler), f)

print("Training Completed! Model saved as knn_model.pkl")
