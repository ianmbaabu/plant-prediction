import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI Plant Disease Detector",
    page_icon="🌱",
    layout="centered"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model.h5")
    return model

model = load_model()

# -------------------------------
# LOAD DISEASE INFO (optional)
# -------------------------------
@st.cache_data
def load_disease_info():
    try:
        with open("disease_info.json", "r") as file:
            return json.load(file)
    except:
        return {}

disease_info = load_disease_info()

# -------------------------------
# CLASS LABELS (EDIT THIS!)
# -------------------------------
class_names = [
    "Healthy",
    "Maize Leaf Blight",
    "Maize Rust",
    "Tomato Early Blight",
    "Tomato Late Blight"
]

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------
def preprocess_image(image):
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0

    # Ensure 3 channels
    if img_array.shape[-1] == 4:
        img_array = img_array[:, :, :3]

    return np.expand_dims(img_array, axis=0)

# -------------------------------
# UI
# -------------------------------
st.title("🌱 AI Plant Disease Detector")
st.write("Upload a plant leaf image to detect diseases.")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

# -------------------------------
# PREDICTION
# -------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing image..."):
        processed_image = preprocess_image(image)

        prediction = model.predict(processed_image)
        predicted_index = np.argmax(prediction)
        predicted_class = class_names[predicted_index]
        confidence = float(np.max(prediction))

    # -------------------------------
    # OUTPUT
    # -------------------------------
    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence:.2%}")

    # -------------------------------
    # EXTRA INFO (if JSON exists)
    # -------------------------------
    if predicted_class in disease_info:
        st.subheader("📖 Disease Information")

        info = disease_info[predicted_class]

        if "description" in info:
            st.write(f"**Description:** {info['description']}")

        if "treatment" in info:
            st.write(f"**Treatment:** {info['treatment']}")

        if "prevention" in info:
            st.write(f"**Prevention:** {info['prevention']}")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & TensorFlow")