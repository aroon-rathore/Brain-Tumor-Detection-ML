import cv2
import numpy as np
import joblib
import json

IMG_SIZE = 150

def preprocess(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.flatten()
    return np.array([img])

print("Loading model...")
model = joblib.load("model_dt.pkl")

print("Loading labels...")
with open("labels.json", "r") as f:
    labels = json.load(f)

# Reverse dictionary mapping
labels = {int(k): v for k, v in labels.items()}

img_path = input("Enter image path: ")

X = preprocess(img_path)
pred = model.predict(X)[0]

print("Predicted Tumor Type:", labels[pred])
