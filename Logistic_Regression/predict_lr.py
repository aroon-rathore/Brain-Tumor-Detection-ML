# predict_lr.py
import cv2
import numpy as np
from skimage.feature import hog
import joblib

# Load the saved model
model = joblib.load("models/logistic_model.pkl")

def predict_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))
    features = hog(img, orientations=9, pixels_per_cell=(8,8),
                   cells_per_block=(2,2), block_norm='L2-Hys')
    features = features.reshape(1, -1)
    prediction = model.predict(features)[0]
    return prediction

# Example usage
# image_path = "dataset/Testing/glioma/image1.jpg"  # replace with any test image
image_path = "Te-me_0011.jpg"

result = predict_image(image_path)
print("Prediction:", result)
