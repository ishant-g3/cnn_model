
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the pre-trained model
# Ensure 'best_model_with_batch_norm.h5' is in the same directory or provide the full path
try:
    model = tf.keras.models.load_model('best_model_with_batch_norm.h5')
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

# Define image preprocessing function
def preprocess_image(image, target_size=(128, 128)):
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    image = np.array(image)
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    image = image / 255.0  # Normalize
    return image

# Define prediction function
def predict_pneumonia(image_array):
    prediction = model.predict(image_array)
    return prediction[0][0]

# Streamlit app layout
st.set_page_config(
    page_title="Pneumonia Detection",
    page_icon=":lungs:",
    layout="centered",
    initial_sidebar_state="auto",
)

st.title("Pneumonia Detection from Chest X-rays")
st.write("Upload a chest X-ray image to classify it as 'Pneumonia' or 'Normal'.")

# File uploader
uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded X-ray Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Preprocess and predict
    processed_image = preprocess_image(image)
    prediction_score = predict_pneumonia(processed_image)

    if prediction_score > 0.5:
        st.error(f"Prediction: Pneumonia (Confidence: {prediction_score:.2f})")
    else:
        st.success(f"Prediction: Normal (Confidence: {1 - prediction_score:.2f})")
