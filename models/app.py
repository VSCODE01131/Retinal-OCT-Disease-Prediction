# app.py
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np

# Path to your model
MODEL_PATH = r"C:\Users\HRC_BYOD\Desktop\Final Projct\models\custom_cnn_best.h5"

# Load the model
model = tf.keras.models.load_model(MODEL_PATH)

# Classes
class_labels = ['AMD', 'CNV', 'CSR', 'DME', 'DR', 'DRUSEN', 'MH', 'NORMAL']

# Streamlit App
st.set_page_config(page_title="Retinal OCT Disease Prediction", layout="centered")
st.title("Retinal OCT Disease Prediction")
st.markdown("Upload an OCT scan image and click **Predict** to get the predicted retinal condition.")

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open the image
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_container_width=True)

    # Predict button
    if st.button("Predict"):
        # Preprocess the image for VGG16
        img_size = (224, 224)  # ✅ Must match model input
        img_array = img.resize(img_size)
        img_array = image.img_to_array(img_array)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)
        pred_class = class_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        # Display result
        st.success(f"Predicted Class: {pred_class}")
        st.info(f"Confidence: {confidence:.2f}%")
