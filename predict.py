"""
Phase 7: Inference Helper
Loads the trained model and runs predictions.
"""
import os
import numpy as np
import tensorflow as tf
from PIL import Image

# ─── Class labels (must match training order) ─────────────────────────────────
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_KEYS  = ["glioma", "meningioma", "notumor", "pituitary"]

# ─── Per-class color palette (used by Flask templates) ───────────────────────
CLASS_COLORS = {
    "Glioma":      "#e63946",
    "Meningioma":  "#f4a261",
    "No Tumor":    "#2a9d8f",
    "Pituitary":   "#a8dadc",
}

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "models", "efficientnet_model.keras"
)

_cached_model = None


def load_model(model_path=None):
    """
    Load (and cache) the Keras model from disk.
    Uses EfficientNetB0 model by default.
    """
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        # Fallback to CNN model
        cnn_path = os.path.join(os.path.dirname(__file__), "models", "cnn_model.keras")
        if os.path.exists(cnn_path):
            path = cnn_path
        else:
            raise FileNotFoundError(
                f"No trained model found. Expected at:\n"
                f"  {DEFAULT_MODEL_PATH}\n"
                f"Run train.py first to create a model."
            )

    print("Loading model from:", path)
    _cached_model = tf.keras.models.load_model(path)
    return _cached_model


def preprocess_image(img_path, target_size=(224, 224)):
    """
    Load and preprocess a single image for inference.

    Returns:
        img_array:   numpy array (1, 224, 224, 3) float32 [0, 1]
        original:    numpy array (224, 224, 3) uint8  [0, 255]
    """
    img      = Image.open(img_path).convert("RGB").resize(target_size)
    original = np.array(img)
    from tensorflow.keras.applications.efficientnet import preprocess_input
    img_arr  = preprocess_input(original.astype(np.float32))
    return np.expand_dims(img_arr, axis=0), original


def predict(model, img_path):
    """
    Run inference on a single image file.

    Returns:
        class_name:   str  — e.g. "Glioma"
        confidence:   float — top class probability [0, 1]
        all_probs:    dict  — {class_name: probability} for all 4 classes
        class_color:  str  — hex color associated with the predicted class
    """
    img_array, _ = preprocess_image(img_path)
    preds        = model.predict(img_array, verbose=0)[0]

    top_idx    = int(np.argmax(preds))
    class_name = CLASS_NAMES[top_idx]
    confidence = float(preds[top_idx])

    all_probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}

    return class_name, confidence, all_probs, CLASS_COLORS[class_name]


def predict_from_array(model, img_array):
    """
    Run inference on a pre-processed numpy array (1, H, W, 3) float32.
    Useful when the array has already been prepared by gradcam.py.
    """
    preds      = model.predict(img_array, verbose=0)[0]
    top_idx    = int(np.argmax(preds))
    class_name = CLASS_NAMES[top_idx]
    confidence = float(preds[top_idx])
    all_probs  = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
    return class_name, confidence, all_probs, CLASS_COLORS[class_name]
