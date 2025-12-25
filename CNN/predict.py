import warnings
warnings.filterwarnings("ignore")
import tensorflow as tf
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)






import tensorflow as tf
import cv2
import numpy as np

# Load model
model = tf.keras.models.load_model("brain_tumor_model.h5")
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])


labels = ["glioma", "meningioma", "notumor", "pituitary"]


# Load image for prediction
img_path = "test_image.jpg"  # replace with your image
img = cv2.imread(img_path)
img = cv2.resize(img, (150,150))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img)
index = np.argmax(prediction)
print("Prediction:", labels[index])

# pred = model.predict(img_array)[0]
# idx = pred.argmax()
# print(f"Prediction: {class_names[idx]}  ({pred[idx]*100:.2f}% confidence)")

