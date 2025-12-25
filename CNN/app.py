import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("brain_tumor_model.h5")
class_names = ["glioma","meningioma","notumor","pituitary"]

st.title("Brain Tumor Classifier")
uploaded = st.file_uploader("Upload MRI image", type=["png","jpg","jpeg"])
if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)
    arr = np.array(img.resize((150,150)))/255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr)
    idx = np.argmax(preds)
    st.write(f"Prediction: **{class_names[idx]}** ({preds[0][idx]*100:.2f}% confidence)")
