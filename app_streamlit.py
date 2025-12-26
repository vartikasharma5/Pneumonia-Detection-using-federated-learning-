import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load the trained federated model
@st.cache_resource
def load_trained_model():
    model = load_model("global_federated_model.h5")
    return model

model = load_trained_model()

# App title
st.title("🩻 Pneumonia Detection App")
st.write("Upload a chest X-ray image to check for pneumonia.")

# File uploader
uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded X-ray", use_column_width=True)
    st.write("Processing...")

    # Preprocess image
    img = img.resize((150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = model.predict(img_array)[0][0]

    # Display result
    if prediction > 0.5:
        st.error(f"⚠️ Predicted: PNEUMONIA ({prediction*100:.2f}% confidence)")
    else:
        st.success(f"✅ Predicted: NORMAL ({(1-prediction)*100:.2f}% confidence)")

    st.write("Raw Prediction Value:", float(prediction))





