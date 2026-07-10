"""
Phase 6: Grad-CAM — Class Activation Mapping
Generates heatmaps showing which regions influenced the model's prediction.
"""
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image


def make_gradcam_heatmap(model, img_array, last_conv_layer_name, pred_index=None):
    """
    Computes Grad-CAM heatmap for a given image and model.

    Args:
        model: Keras model
        img_array: preprocessed image array, shape (1, H, W, 3)
        last_conv_layer_name: name of the last convolutional layer
        pred_index: class index to explain (None = top predicted class)

    Returns:
        heatmap: numpy array (H, W) with values in [0, 1]
    """
    # Check for nested sub-model (e.g., EfficientNetB0)
    sub_model = None
    sub_model_idx = -1
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            sub_model = layer
            sub_model_idx = i
            break

    if sub_model is not None:
        grad_model = tf.keras.models.Model(
            inputs=[sub_model.inputs],
            outputs=[sub_model.get_layer(last_conv_layer_name).output, sub_model.output]
        )
        
        with tf.GradientTape() as tape:
            x = img_array
            for layer in model.layers[:sub_model_idx]:
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    x = layer(x)
                
            last_conv_output, x = grad_model(x)
            
            for layer in model.layers[sub_model_idx+1:]:
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    x = layer(x)
            preds = x
            
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

    else:
        grad_model = tf.keras.models.Model(
            inputs=[model.inputs],
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )

        with tf.GradientTape() as tape:
            last_conv_output, preds = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

    # Gradient of the class score w.r.t. last conv layer outputs
    grads = tape.gradient(class_channel, last_conv_output)

    # Pool gradients over spatial dimensions → importance weights per feature map
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature maps by their importance
    last_conv_output = last_conv_output[0]
    heatmap = last_conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return np.float32(heatmap.numpy())


def apply_gradcam(original_img_array, heatmap, alpha=0.4):
    """
    Superimposes the Grad-CAM heatmap on the original image.

    Args:
        original_img_array: numpy array (H, W, 3) uint8 [0-255]
        heatmap: numpy array (h, w) float [0, 1]
        alpha: blending factor for overlay

    Returns:
        heatmap_colored: colorized heatmap as uint8 (H, W, 3)
        overlay: blended image as uint8 (H, W, 3)
    """
    H, W = original_img_array.shape[:2]

    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # Apply colormap (COLORMAP_JET gives blue→green→red)
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = cv2.addWeighted(original_img_array, 1 - alpha, heatmap_colored, alpha, 0)

    return heatmap_colored, overlay


def get_last_conv_layer_name(model):
    """
    Auto-detect the last convolutional layer name from a Keras model.
    Falls back to searching layer types.
    """
    # First, check if there's a nested sub-model (like EfficientNet)
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return get_last_conv_layer_name(layer)

    # For EfficientNetB0, the last conv layer is typically 'top_conv'
    # For custom CNNs, we search backwards
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D,)):
            return layer.name
        # Handle EfficientNet's internal conv layers
        if "conv" in layer.name.lower() and hasattr(layer, "output"):
            try:
                _ = layer.output
                return layer.name
            except Exception:
                continue
    raise ValueError("Could not find a convolutional layer in the model.")


def generate_gradcam_trio(img_path, model, target_size=(224, 224), pred_index=None):
    """
    Full pipeline: loads image → runs inference → generates Grad-CAM trio.

    Returns:
        original:        numpy array (H, W, 3) uint8
        heatmap_colored: numpy array (H, W, 3) uint8
        overlay:         numpy array (H, W, 3) uint8
        predicted_class: int
        confidence:      float
    """
    # Load & preprocess
    img = Image.open(img_path).convert("RGB").resize(target_size)
    original = np.array(img)  # uint8 [0, 255]

    from tensorflow.keras.applications.efficientnet import preprocess_input
    img_array = preprocess_input(original.astype(np.float32))
    img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    # Predict
    preds          = model.predict(img_array, verbose=0)[0]
    predicted_class = int(np.argmax(preds))
    confidence      = float(preds[predicted_class])

    if pred_index is None:
        pred_index = predicted_class

    # Find last conv layer
    conv_layer_name = get_last_conv_layer_name(model)

    # Generate heatmap
    heatmap = make_gradcam_heatmap(model, img_array, conv_layer_name, pred_index)

    # Apply overlay
    heatmap_colored, overlay = apply_gradcam(original, heatmap)

    return original, heatmap_colored, overlay, predicted_class, confidence


def save_gradcam_images(img_path, model, save_dir, prefix="gradcam"):
    """
    Saves the Grad-CAM trio (original, heatmap, overlay) to disk.

    Returns: dict with file paths for each image.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    original, heatmap_colored, overlay, pred_class, confidence = \
        generate_gradcam_trio(img_path, model)

    paths = {}
    for name, arr in [("original", original), ("heatmap", heatmap_colored), ("overlay", overlay)]:
        out_path = os.path.join(save_dir, f"{prefix}_{name}.png")
        Image.fromarray(arr).save(out_path)
        paths[name] = out_path

    return paths, pred_class, confidence
