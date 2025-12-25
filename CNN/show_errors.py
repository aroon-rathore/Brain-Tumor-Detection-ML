import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TEST_DIR = "dataset/Testing"
IMG_SIZE = (150,150)
BATCH = 32
CLASS_NAMES = ["glioma","meningioma","notumor","pituitary"]

model = tf.keras.models.load_model("brain_tumor_model.h5")

test_gen = ImageDataGenerator(rescale=1/255).flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', shuffle=False)

preds = model.predict(test_gen, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes
filenames = test_gen.filepaths

# find misclassified
mis_idx = np.where(y_pred != y_true)[0]

print(f"Total misclassified: {len(mis_idx)}")
for i in mis_idx[:12]:  # show first 12 wrong
    img = load_img(filenames[i], target_size=IMG_SIZE)
    plt.imshow(img)
    plt.title(f"True: {CLASS_NAMES[y_true[i]]}  Pred: {CLASS_NAMES[y_pred[i]]}")
    plt.axis('off')
    plt.show()
