import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TEST_DIR = "dataset/Testing"
IMG_SIZE = (150, 150)
BATCH = 32
CLASS_NAMES = ["glioma","meningioma","notumor","pituitary"]

# load model
model = tf.keras.models.load_model("brain_tumor_model.h5")

# prepare generator (do NOT shuffle so labels align)
test_gen = ImageDataGenerator(rescale=1/255).flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH, class_mode='categorical', shuffle=False)

# evaluate
loss, acc = model.evaluate(test_gen, verbose=1)
print(f"Test loss: {loss:.4f}  Test accuracy: {acc:.4f}")

# predictions
pred_probs = model.predict(test_gen, verbose=1)
y_pred = np.argmax(pred_probs, axis=1)
y_true = test_gen.classes

# report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
