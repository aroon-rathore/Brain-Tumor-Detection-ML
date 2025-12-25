import cv2
import os
import numpy as np
import json

IMG_SIZE = 150

def load_data(data_path):
    images = []
    labels = []
    label_dict = {}
    current_label = 0

    # Map folder names to numbers
    for folder in sorted(os.listdir(data_path)):
        folder_path = os.path.join(data_path, folder)

        if not os.path.isdir(folder_path):
            continue

        label_dict[current_label] = folder
        print(f"Loading {folder}...")

        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_file)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.flatten()

                images.append(img)
                labels.append(current_label)

            except:
                continue

        current_label += 1

    # Save label mapping for future predictions
    with open("labels.json", "w") as f:
        json.dump(label_dict, f)

    return np.array(images), np.array(labels)
