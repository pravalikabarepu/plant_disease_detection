import os
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.models import Model


# ----------------------------------
# 1. Project paths
# ----------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "plant_disease_efficientnet.keras"
)


# ----------------------------------
# 2. Disease class names
# ----------------------------------

class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]


# ----------------------------------
# 3. Load trained model
# ----------------------------------

@st.cache_resource
def load_trained_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# ----------------------------------
# 4. Grad-CAM feature model
# ----------------------------------

@st.cache_resource
def create_gradcam_model():

    model = load_trained_model()

    base_model = model.get_layer("efficientnetb0")

    feature_model = Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("top_conv").output,
            base_model.output
        ]
    )

    return feature_model


# ----------------------------------
# 5. Generate Grad-CAM
# ----------------------------------

def generate_gradcam(img_array):

    model = load_trained_model()
    feature_model = create_gradcam_model()

    with tf.GradientTape() as tape:

        conv_outputs, features = feature_model(
            img_array,
            training=False
        )

        x = features

        # Apply classification layers
        for layer in model.layers[2:]:

            if isinstance(layer, tf.keras.layers.Dropout):
                x = layer(x, training=False)
            else:
                x = layer(x)

        predictions = x

        predicted_class = tf.argmax(predictions[0])

        class_score = predictions[:, predicted_class]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return (
        heatmap.numpy(),
        int(predicted_class.numpy()),
        predictions.numpy()
    )


# ----------------------------------
# 6. Disease recommendations
# ----------------------------------

def get_recommendation(disease):

    if "healthy" in disease.lower():

        return (
            "The model classifies this leaf as healthy. "
            "Continue regular plant monitoring and maintain "
            "appropriate watering and growing conditions."
        )

    return (
        "The model has detected a possible disease pattern. "
        "Consider isolating affected plants where practical, "
        "removing severely affected plant debris safely, "
        "avoiding prolonged leaf wetness, and monitoring "
        "nearby plants. Consult a local agricultural expert "
        "for confirmation and suitable treatment."
    )


# ----------------------------------
# 7. Streamlit page configuration
# ----------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

# ----------------------------------
# CUSTOM DASHBOARD THEME
# ----------------------------------
st.markdown("""
<style>

.stApp {
    background: #102B24;
    color: #F0F5ED;
}

.block-container {
    max-width: 1150px;
    padding: 0.5rem 1.5rem 0.3rem 1.5rem;
}

h1 {
    color: #B7E4A8 !important;
    font-size: 27px !important;
    margin: 0 !important;
    padding: 0 !important;
}

h2, h3 {
    color: #B7E4A8 !important;
    font-size: 17px !important;
    margin: 3px 0 !important;
    padding: 0 !important;
}

p, label {
    color: #E0EBDD !important;
    font-size: 13px !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0.45rem;
}

[data-testid="stHorizontalBlock"] {
    gap: 1rem;
}

[data-testid="stMetric"] {
    background: #1D4034;
    padding: 7px 12px;
    border-radius: 9px;
}

[data-testid="stMetricLabel"] {
    color: #B7E4A8 !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
    font-size: 21px !important;
}

.stButton button {
    background: #A3D977;
    color: #102B24;
    font-weight: bold;
    border: none;
    border-radius: 8px;
    min-height: 36px;
}

[data-testid="stFileUploader"] {
    background: #1D4034;
    padding: 5px;
    border-radius: 8px;
}

[data-testid="stFileUploader"] section {
    padding: 5px;
}

.stAlert {
    padding: 7px 12px;
    margin: 3px 0;
}

hr {
    margin: 5px 0 !important;
    border-color: #42634D;
}

footer {
    visibility: hidden;
}
/* Compact file uploader */

[data-testid="stFileUploader"] {
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
}

[data-testid="stFileUploaderDropzone"] {
    min-height: 55px !important;
    padding: 5px 10px !important;
    gap: 5px !important;
    background: #1D4034 !important;
    border: 1px dashed #A3D977 !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploaderDropzone"] > div {
    gap: 4px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    min-height: 30px !important;
    padding: 3px 10px !important;
    font-size: 12px !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    font-size: 12px !important;
    padding: 0 !important;
}

[data-testid="stFileUploaderFile"] {
    padding: 3px !important;
    margin: 3px 0 !important;
}
</style>
""", unsafe_allow_html=True)
# ----------------------------------
# 8. Application heading
# ----------------------------------

st.title("🌿 Plant Disease Detection")

st.write(
    "Upload a plant leaf image to identify its possible "
    "disease category using the EfficientNetB0 deep learning model."
)

st.divider()


# ----------------------------------
# 9. Image upload
# ----------------------------------

# ----------------------------------
# ----------------------------------
# COMPACT SINGLE-SCREEN DASHBOARD
# ----------------------------------

st.title("🌿 Plant Disease Detection")
st.caption("EfficientNetB0 | AI-Powered Agricultural Disease Analysis")

left, right = st.columns([1, 1.5])

with left:

    st.subheader("📤 Upload Leaf")

    uploaded_file = st.file_uploader(
        "Choose JPG / PNG",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, width=210)

        predict_clicked = st.button(
            "🔍 Detect Disease",
            use_container_width=True
        )

    else:
        predict_clicked = False
        st.info("Upload a leaf image to start.")

with right:

    st.subheader("📊 Prediction")

    if uploaded_file is not None and predict_clicked:

        with st.spinner("Analyzing..."):

            processed_image = image.resize((224, 224))

            img_array = np.array(
                processed_image,
                dtype=np.float32
            )

            img_array = np.expand_dims(img_array, axis=0)

            heatmap, predicted_class, predictions = generate_gradcam(
                img_array
            )

            predicted_disease = class_names[predicted_class]

            confidence = float(np.max(predictions) * 100)

            heatmap_resized = tf.image.resize(
                heatmap[..., np.newaxis],
                (224, 224)
            ).numpy().squeeze()

            heatmap_colored = plt.get_cmap("jet")(
                heatmap_resized
            )[:, :, :3]

            heatmap_colored = (
                heatmap_colored * 255
            ).astype(np.uint8)

            overlay = (
                0.6 * np.array(processed_image).astype(np.float32)
                + 0.4 * heatmap_colored.astype(np.float32)
            )

            overlay = np.clip(
                overlay, 0, 255
            ).astype(np.uint8)

        st.metric(
            "Predicted Disease",
            predicted_disease.replace("_", " ")
        )

        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        st.subheader("🔥 Grad-CAM Analysis")

        c1, c2 = st.columns(2)

        with c1:
            st.image(
                processed_image,
                caption="Original Leaf",
                width=190
            )

        with c2:
            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                width=190
            )

        st.subheader("🌱 Recommendation")

        st.info(get_recommendation(predicted_disease))

    else:

        st.info("Prediction results will appear here.")

st.divider()

st.caption(
    "Automated Plant Disease Detection | Deep Learning | Agriculture Technology"
)


# ----------------------------------
# 10. Prediction
# ----------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Leaf Image")

    st.image(
        image,
        caption="Uploaded Image",
        width=350
    )

    if st.button("Detect Plant Disease", type="primary"):

        with st.spinner("Analyzing leaf image..."):

            # Resize image
            processed_image = image.resize((224, 224))

            # Convert image to array
            img_array = np.array(
                processed_image,
                dtype=np.float32
            )

            img_array = np.expand_dims(
                img_array,
                axis=0
            )

            # Generate prediction and Grad-CAM
            heatmap, predicted_class, predictions = generate_gradcam(
                img_array
            )

            predicted_disease = class_names[predicted_class]

            confidence = float(
                np.max(predictions) * 100
            )

            # Resize heatmap
            heatmap_resized = tf.image.resize(
                heatmap[..., np.newaxis],
                (224, 224)
            ).numpy().squeeze()

            # Convert heatmap to colour
            heatmap_colored = plt.get_cmap("jet")(
                heatmap_resized
            )[:, :, :3]

            heatmap_colored = (
                heatmap_colored * 255
            ).astype(np.uint8)

            # Create overlay
            overlay = (
                0.6 * np.array(processed_image).astype(np.float32)
                + 0.4 * heatmap_colored.astype(np.float32)
            )

            overlay = np.clip(
                overlay, 0, 255
            ).astype(np.uint8)

        # ----------------------------------
        # 11. Display prediction
        # ----------------------------------

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Disease",
                predicted_disease.replace("_", " ")
            )

        with col2:

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

        # ----------------------------------
        # 12. Display Grad-CAM
        # ----------------------------------

        st.subheader("Grad-CAM Visualization")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                processed_image,
                caption="Original Leaf Image",
                use_container_width=True
            )

        with col2:

            st.image(
                overlay,
                caption="Grad-CAM Heatmap Overlay",
                use_container_width=True
            )

        # ----------------------------------
        # 13. Recommendations
        # ----------------------------------

        st.subheader("General Recommendations")

        st.info(
            get_recommendation(predicted_disease)
        )

        st.caption(
            "This is an AI-generated prediction, not a confirmed "
            "agricultural diagnosis. Consult an agricultural expert "
            "before deciding on treatment."
        )

        st.success("Prediction completed successfully!")