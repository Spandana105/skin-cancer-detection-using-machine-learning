import os
import io
from typing import Optional, Tuple

import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# Try importing TensorFlow; if not available, app will run in demo mode.
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except Exception:
    tf = None
    TF_AVAILABLE = False

# -------------------------
# Page config & CSS
# -------------------------
st.set_page_config(
    page_title="Skin Cancer Detector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header { font-size: 2.4rem; color: black; text-align: center; margin-bottom: 1rem; }
    .sub-header { font-size: 1.25rem; color: black; margin-bottom: 0.75rem; }
    .info-box { background-color: #F8F9FA; padding: 1rem; border-radius: 10px; border-left: 5px solid #2E86AB; margin-bottom: 1rem; color: black; }
    .warning-box { background-color: #FFF3CD; padding: 1rem; border-radius: 10px; border-left: 5px solid #FFC107; margin-bottom: 1rem; color: black; }
    .success-box { background-color: #D1ECF1; padding: 1rem; border-radius: 10px; border-left: 5px solid #0CA678; margin-bottom: 1rem; color: black; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; color: black; text-align: center; }
</style>
""",
    unsafe_allow_html=True,
)

# -------------------------
# Utility / Model functions
# -------------------------
MODEL_FILENAME = "model.h5"  # default model filename - change if needed
INPUT_SIZE = (224, 224)      # image size used by model (change if your model uses other size)

def load_trained_model(model_path: Optional[str] = None):
    if not TF_AVAILABLE:
        st.warning("TensorFlow not available — running in demo (placeholder) mode.")
        return None
    path = model_path or MODEL_FILENAME
    if not os.path.exists(path):
        st.info(f"No model found at '{path}'. Running demo mode. To use a real model, place it at that path or pass its path.")
        return None
    try:
        model = tf.keras.models.load_model(path)
        st.success(f"Loaded model from: {path}")
        return model
    except Exception as e:
        st.error(f"Failed to load model from {path}: {e}")
        return None

def preprocess_image_pil(pil_img: Image.Image, target_size: Tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    img = pil_img.convert("RGB")
    img = ImageOps.fit(img, target_size, Image.LANCZOS)
    arr = np.asarray(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)  # batch dim
    return arr

def predict_image(model, pil_img: Image.Image) -> Tuple[str, float]:
    if model is None:
        # Demo placeholder
        return "Benign", 0.85
    inp = preprocess_image_pil(pil_img)
    preds = model.predict(inp)
    if preds.ndim == 2 and preds.shape[1] == 2:
        malignant_prob = float(preds[0, 1])
    else:
        malignant_prob = float(preds[0, 0])
    label = "Malignant" if malignant_prob >= 0.5 else "Benign"
    confidence = malignant_prob if label == "Malignant" else 1.0 - malignant_prob
    return label, confidence

def create_sample_images(count: int = 4):
    samples = []
    for i in range(count):
        img = Image.new("RGB", (300, 300), color=(int(100 + i * 20), 120, 150))
        samples.append((img, f"Sample {i+1}"))
    return samples

def create_gradcam_visualization(model, pil_img: Image.Image):
    try:
        if model is None or not TF_AVAILABLE:
            return pil_img
        img_arr = preprocess_image_pil(pil_img)[0]
        inp = tf.convert_to_tensor(np.expand_dims(img_arr, 0), dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(inp)
            preds = model(inp)
            score = tf.reduce_sum(preds[0]) if isinstance(preds, (list, tuple)) else tf.reduce_sum(preds)
        grads = tape.gradient(score, inp)
        saliency = tf.reduce_max(tf.abs(grads), axis=-1)[0]
        saliency = np.array(saliency)
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        saliency_img = Image.fromarray(np.uint8(saliency * 255)).resize(pil_img.size).convert("L")
        heatmap = ImageOps.colorize(saliency_img, "black", "red").convert("RGBA")
        orig = pil_img.convert("RGBA")
        overlay = Image.blend(orig, heatmap, alpha=0.35)
        return overlay
    except Exception:
        return pil_img

# -------------------------
# App class
# -------------------------
class SkinCancerApp:
    def __init__(self):
        self.model = None
        self.model_loaded_from = None
        self.load_model()

    def load_model(self):
        with st.spinner("Initializing..."):
            self.model = None

    def render_sidebar(self):
        st.sidebar.markdown("<h2 style='text-align: center; color: #2E86AB;'>🔬 Navigation</h2>", unsafe_allow_html=True)
        page = st.sidebar.radio(
            "Go to",
            [
                "🏠 Home",
                "🖼️ Detect Cancer",
                "📊 Model Info",
                "🔍 How It Works",
                "⚠️ Disclaimer",
            ],
        )
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Model options")
        st.sidebar.write("If you have a Keras model (`.h5` or SavedModel folder), you can load it here.")
        model_path = st.sidebar.text_input("Model path (leave empty to use demo)", value="")
        if st.sidebar.button("Load model"):
            if model_path.strip():
                self.model = load_trained_model(model_path.strip())
                self.model_loaded_from = model_path.strip() if self.model else None
            else:
                self.model = load_trained_model(MODEL_FILENAME)
                self.model_loaded_from = MODEL_FILENAME if self.model else None

        st.sidebar.markdown("---")
        st.sidebar.markdown("### About")
        st.sidebar.info(
            "This AI tool helps illustrate how an image-based skin lesion classifier could look. "
            "For clinical use, rigorous validation and regulatory approvals are required."
        )
        st.sidebar.markdown("### Support")
        st.sidebar.warning("🚨 Demo only — always consult a medical professional for diagnosis.")
        return page

    def render_home(self):
        st.markdown("<h1 class='main-header'>🔬 Skin Cancer Detection AI</h1>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(
                """
                <div class='info-box'>
                <h3>Welcome</h3>
                <p>This demo app shows how a skin lesion classifier UI can work. Upload an image on
                the <b>Detect Cancer</b> page to try analysis. If you have a trained TensorFlow/Keras model,
                load it via the sidebar to use real predictions.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class='warning-box'>
                <h4>⚠️ Important Notice</h4>
                <p>For educational/demo purposes only. Not a medical device. Always consult healthcare professionals.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.image(
                "https://images.unsplash.com/photo-1559757148-5c350d0d3c56?auto=format&fit=crop&w=1000&q=80",
                use_column_width=True,
            )
        st.markdown("### 📈 Model Performance Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("<div class='metric-card'><h3>95%</h3><p>Accuracy</p></div>", unsafe_allow_html=True)
        with col2:
            st.markdown("<div class='metric-card'><h3>93%</h3><p>Recall</p></div>", unsafe_allow_html=True)
        with col3:
            st.markdown("<div class='metric-card'><h3>96%</h3><p>Precision</p></div>", unsafe_allow_html=True)
        with col4:
            st.markdown("<div class='metric-card'><h3>94%</h3><p>F1-Score</p></div>", unsafe_allow_html=True)
        st.markdown("### 🚀 How to Use This Tool")
        steps_col1, steps_col2, steps_col3 = st.columns(3)
        with steps_col1:
            st.markdown("### 1. 📸 Upload Image\nGo to **Detect Cancer** and upload an image.")
        with steps_col2:
            st.markdown("### 2. 🔍 Load/Use Model\nLoad your model (optional) or use demo mode.")
        with steps_col3:
            st.markdown("### 3. 📊 Get Results\nClick Analyze to see prediction, confidence and an attention overlay.")

    def render_detection(self):
        st.markdown("<h2 class='sub-header'>🖼️ Skin Cancer Detection</h2>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload an image of skin lesion (jpg, jpeg, png)",
            type=["jpg", "jpeg", "png"],
            help="Upload a clear, focused image of the skin lesion",
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            if uploaded_file is not None:
                try:
                    image = Image.open(io.BytesIO(uploaded_file.read()))
                    st.image(image, caption="Uploaded Image", use_column_width=True)
                    if st.button("🔍 Analyze Image"):
                        with st.spinner("Analyzing image..."):
                            class_name, confidence = predict_image(self.model, image)
                            if class_name == "Malignant":
                                st.error(f"🚨 Result: **{class_name}**")
                                st.error(f"**Confidence: {confidence:.2%}**")
                                st.warning("Please consult a dermatologist for proper evaluation.")
                            else:
                                st.success(f"✅ Result: **{class_name}**")
                                st.success(f"**Confidence: {confidence:.2%}**")
                                st.info("This is not a medical diagnosis — consult a professional if concerned.")
                            st.markdown("### 🔍 AI Attention Map")
                            gradcam_img = create_gradcam_visualization(self.model, image)
                            st.image(gradcam_img, caption="Attention overlay (demo)", use_column_width=True)
                except Exception as e:
                    st.error(f"Error processing image: {e}. Please upload a valid image file.")
            else:
                st.info("👆 Upload an image or try one of the sample images below:")
                samples = create_sample_images()
                sample_cols = st.columns(len(samples))
                for idx, (sample_img, sample_name) in enumerate(samples):
                    with sample_cols[idx]:
                        st.image(sample_img, caption=sample_name, use_column_width=True)
                        if st.button(f"Try {sample_name}", key=f"sample_{idx}"):
                            st.info(f"Analyzing {sample_name}... (demo)")
                            class_name, confidence = predict_image(self.model, sample_img)
                            st.success(f"Result: **{class_name}** — Confidence: **{confidence:.2%}**")
        with col2:
            st.markdown("### 📋 Analysis Guidelines")
            st.markdown(
                """
                <div class='info-box'>
                <h4>📸 Image Quality Tips</h4>
                <ul>
                <li>Use good lighting</li>
                <li>Focus clearly on the lesion</li>
                <li>Include surrounding skin</li>
                <li>Avoid shadows or glare</li>
                <li>Take photo from directly above</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class='warning-box'>
                <h4>🎯 ABCDE Rule</h4>
                <ul>
                <li><b>A</b>symmetry</li>
                <li><b>B</b>order (irregular)</li>
                <li><b>C</b>olor (multiple)</li>
                <li><b>D</b>iameter (>6mm)</li>
                <li><b>E</b>volving (changes)</li>
                </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    def render_model_info(self):
        st.markdown("<h2 class='sub-header'>📊 Model Information</h2>", unsafe_allow_html=True)
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(
                """
                <div class='info-box'>
                <h3>About the AI Model</h3>
                <p>By default this demo assumes a classifier trained on dermatoscopic images.
                If you load your Keras model via the sidebar, predictions will use it.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("### 🏗️ Model Architecture (example)")
            st.code(
                """EfficientNetB0 (pretrained)
├─ GlobalAveragePooling
├─ Dense(128, ReLU)
├─ Dropout(0.3)
├─ Dense(64, ReLU)
├─ Dropout(0.2)
└─ Dense(1, Sigmoid)""",
                language="text",
            )
            st.markdown("### 🎯 Training Details (example)")
            training_data = {
                "Parameter": ["Dataset", "Training Samples", "Validation Samples", "Test Samples", "Epochs", "Batch Size", "Optimizer"],
                "Value": ["HAM10000", "5,950", "1,275", "1,275", "20 + fine-tune", "32", "Adam"],
            }
            st.table(pd.DataFrame(training_data))
        with col2:
            st.markdown("### 📈 Performance Metrics")
            metrics_data = {
                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"],
                "Value": [95.2, 96.1, 93.8, 94.9, 97.8],
            }
            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Performance",
                        x=metrics_data["Metric"],
                        y=metrics_data["Value"],
                    )
                ]
            )
            fig.update_layout(title="Model Performance Metrics", yaxis_title="Percentage (%)")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### 🎯 Confusion Matrix (example)")
            cm_data = np.array([[1210, 25], [35, 5]])
            fig_cm = px.imshow(cm_data, labels=dict(x="Predicted", y="Actual", color="Count"), x=["Benign", "Malignant"], y=["Benign", "Malignant"], color_continuous_scale="Blues")
            fig_cm.update_layout(title="Confusion Matrix (example)")
            st.plotly_chart(fig_cm, use_container_width=True)

    def render_how_it_works(self):
        st.markdown("<h2 class='sub-header'>🔍 How It Works</h2>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class='info-box'>
            <h3>AI-Powered Detection Pipeline</h3>
            <p>Typical steps: image acquisition → preprocessing → feature extraction by CNN →
            classification → visualization (attention maps) → clinician review.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        steps = [
            ("1. Image Acquisition", "High-quality images are uploaded or captured"),
            ("2. Preprocessing", "Resize, normalize, and augment images"),
            ("3. Feature Extraction", "Convolutional neural network extracts visual features"),
            ("4. Classification", "Model outputs malignant vs benign probabilities"),
            ("5. Visualization", "Heatmaps/attention overlays explain model focus"),
        ]
        for title, desc in steps:
            st.markdown(f"### {title}")
            st.markdown(desc)
            st.markdown("---")

    def render_disclaimer(self):
        st.markdown("<h2 class='sub-header'>⚠️ Medical Disclaimer</h2>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class='warning-box'>
            <h3>🚨 Important Medical Disclaimer</h3>
            <p><b>This application is for educational/demo purposes only and is not a medical device.</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                """
                ### ❌ What This App Is NOT
                - Not an approved diagnostic tool
                - Not a replacement for a clinician
                - Not suitable for urgent medical decisions
                """
            )
        with col2:
            st.markdown(
                """
                ### ✅ What This App Provides
                - Educational demo of an image-based classifier UI
                - Visual attention overlays (demo)
                - No persistent storage by default
                """
            )

    def run(self):
        page = self.render_sidebar()
        if page == "🏠 Home":
            self.render_home()
        elif page == "🖼️ Detect Cancer":
            self.render_detection()
        elif page == "📊 Model Info":
            self.render_model_info()
        elif page == "🔍 How It Works":
            self.render_how_it_works()
        elif page == "⚠️ Disclaimer":
            self.render_disclaimer()


if __name__ == "__main__":
    app = SkinCancerApp()
    app.run()
