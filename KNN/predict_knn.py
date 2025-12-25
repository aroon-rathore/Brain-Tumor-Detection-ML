import cv2
import numpy as np
import pickle

CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]

# Load model
with open("knn_model.pkl", "rb") as f:
    knn, scaler = pickle.load(f)

def extract_features(img):
    img = cv2.resize(img, (128, 128))
    return img.flatten()

def predict_image(path):
    img = cv2.imread(path)
    if img is None:
        print("Error: Image not found!")
        return
    
    features = extract_features(img)
    features = scaler.transform([features])

    prediction = knn.predict(features)[0]
    print("Prediction:", CATEGORIES[prediction])

# TEST
image_path = "test_image.jpg"  # change accordingly
predict_image(image_path)
