import numpy as np
from PIL import Image
import io
import os

# streamlit is used for user-visible warnings and messages inside the app
try:
    import streamlit as st
except Exception:
    # If streamlit not installed (rare when running the streamlit app), provide a minimal stub
    class _Stub:
        def warning(self, *args, **kwargs): print("WARNING:", *args)
        def info(self, *args, **kwargs): print("INFO:", *args)
        def error(self, *args, **kwargs): print("ERROR:", *args)
    st = _Stub()

# Try to import tensorflow but degrade gracefully if not present.
TF_AVAILABLE = True
try:
    import tensorflow as tf
except Exception:
    tf = None
    TF_AVAILABLE = False

def load_trained_model(model_path='models/skin_cancer_model.h5'):
    """
    Load a trained Keras model if TensorFlow is available and the model exists.
    Returns:
      - model object if loaded successfully
      - None if TensorFlow is not available or the model file is missing/corrupt
    """
    if not TF_AVAILABLE:
        st.warning("TensorFlow is not installed. Model-based prediction will not be available. Running in demo mode.")
        return None

    if not os.path.exists(model_path):
        st.warning(f"Trained model not found at '{model_path}'. Please train or place the model file there.")
        return None

    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.warning(f"Failed to load model: {e}")
        return None

def preprocess_image_pil(img: Image.Image, target_size=(224, 224)):
    """
    Preprocess a PIL image for model inference.
    Returns a NumPy array suitable for either TF or demo usage.
    """
    # Resize and convert to RGB
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size)
    arr = np.asarray(img).astype("float32")
    # Normalize to [0,1]
    arr = arr / 255.0
    # Expand dims to create batch dimension
    arr = np.expand_dims(arr, axis=0)  # shape (1, H, W, C)
    # If TensorFlow is available and using a TF model, optionally apply TF preprocessing for chosen architecture.
    if TF_AVAILABLE:
        try:
            # Example: if using MobileNetV2 / many Keras models:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            arr = preprocess_input(arr * 255.0)  # preprocess_input expects 0-255
        except Exception:
            # If that fails, keep normalized arr in [0,1]
            pass
    return arr

def predict_image(model, img: Image.Image):
    """
    Predict class for a single PIL Image.
    Returns: (class_name, confidence)
      - class_name: "Malignant" or "Benign" (string)
      - confidence: float in [0,1]
    If no model is provided (model is None), returns a demo/random prediction.
    """
    if model is None or not TF_AVAILABLE:
        # Demo behavior: random prediction for UI testing
        confidence = float(np.random.rand(1)[0])
        class_name = "Malignant" if confidence > 0.5 else "Benign"
        # Convert confidence to be meaningful (probability of predicted class)
        pred_conf = confidence if confidence > 0.5 else 1.0 - confidence
        return class_name, float(np.round(pred_conf, 3))

    # If we have a TF model, preprocess and call model.predict
    try:
        arr = preprocess_image_pil(img)
        preds = model.predict(arr)
        # Try a flexible way to interpret model output:
        # If model outputs a single float (sigmoid), take preds[0][0]
        # If model outputs probabilities for 2 classes, take softmax/probabilities
        confidence = None
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        preds = np.asarray(preds)
        if preds.ndim == 2 and preds.shape[1] == 1:
            confidence = float(preds[0][0])
            class_name = "Malignant" if confidence > 0.5 else "Benign"
            pred_conf = confidence if confidence > 0.5 else 1.0 - confidence
        elif preds.ndim == 2 and preds.shape[1] == 2:
            # two-class probabilities
            malignant_prob = float(preds[0][1])
            benign_prob = float(preds[0][0])
            if malignant_prob >= benign_prob:
                class_name = "Malignant"
                pred_conf = malignant_prob
            else:
                class_name = "Benign"
                pred_conf = benign_prob
        else:
            # Fallback: use the first output as "confidence" for Malignant
            confidence = float(np.squeeze(preds)[0])
            class_name = "Malignant" if confidence > 0.5 else "Benign"
            pred_conf = confidence if confidence > 0.5 else 1.0 - confidence

        return class_name, float(np.round(pred_conf, 3))
    except Exception as e:
        st.warning(f"Prediction failed: {e}. Returning demo prediction.")
        # demo fallback
        confidence = float(np.random.rand(1)[0])
        class_name = "Malignant" if confidence > 0.5 else "Benign"
        pred_conf = confidence if confidence > 0.5 else 1.0 - confidence
        return class_name, float(np.round(pred_conf, 3))


def create_sample_images(count=4, target_size=(224, 224)):
    """Create sample images (random) for demo / UI preview"""
    samples = []
    for i in range(count):
        img_array = (np.random.rand(*target_size, 3) * 255).astype("uint8")
        img = Image.fromarray(img_array)
        samples.append((img, f"Sample {i+1}"))
    return samples
