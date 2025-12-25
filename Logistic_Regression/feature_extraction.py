# feature_extraction.py
import cv2
import os
import numpy as np
from skimage.feature import hog

def extract_features_labels(dataset_path):
    features = []
    labels = []
    
    classes = os.listdir(dataset_path)
    
    for label in classes:
        class_folder = os.path.join(dataset_path, label)
        if not os.path.isdir(class_folder):
            continue
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (128, 128))
            hog_features = hog(img, orientations=9, pixels_per_cell=(8,8),
                               cells_per_block=(2,2), block_norm='L2-Hys')
            features.append(hog_features)
            labels.append(label)
    
    return np.array(features), np.array(labels)
