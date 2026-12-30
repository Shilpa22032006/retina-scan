"""Grad-CAM heatmap generation for the EfficientNetB0 DR model.

Grad-CAM highlights the image areas that had the most influence on the
predicted class. It is an explanation aid only, not a medical finding.

The trained model wraps a MobileNetV2 base model, so the target layer
"out_relu" is nested inside a sub-model. The helpers below handle that.
"""

import cv2
import numpy as np
import tensorflow as tf

from utils import IMG_SIZE, letterbox_resize

# Last activation layer of EfficientNetB0 (its final ReLU after the last block).
TARGET_LAYER_NAME = "top_activation"


def _find_target_layer(model):
    """Find the target layer. Search the full model first, then nested models.

    Returns (target_layer, base_model). base_model is the model that directly
    contains the target layer (a nested base model, or the full model itself).
    """
    # Case 1: the layer is a direct child of the full model.
    try:
        return model.get_layer(TARGET_LAYER_NAME), model
    except Exception:
        pass

    # Case 2: the layer is inside a nested base model (e.g. MobileNetV2).
    for layer in getattr(model, "layers", []):
        if hasattr(layer, "layers"):
            try:
                return layer.get_layer(TARGET_LAYER_NAME), layer
            except Exception:
                continue

    raise ValueError(f"Layer '{TARGET_LAYER_NAME}' was not found in the model.")


def _build_grad_model(model, target_layer, base):
    """Build a model that returns (conv feature maps, predictions).

    Tries the direct connection first. If the layer is nested and the direct
    connection fails, it rebuilds the graph: base model -> remaining layers.
    """
    # Direct connection works when Keras can trace the nested tensor to the
    # outer model input.
    try:
        return tf.keras.Model(model.inputs, [target_layer.output, model.output])
    except Exception:
        pass

    # Fallback: rebuild the graph from the layers list.
    # This needs base_model.output to be the target layer (true for MobileNetV2
    # with include_top=False and no extra pooling), so check the shape first.
    try:
        base_index = model.layers.index(base)
        remaining_layers = model.layers[base_index + 1:]

        # The base output must have the same shape as the target layer output.
        if tuple(base.output.shape) != tuple(target_layer.output.shape):
            raise ValueError("Base model output does not match the target layer output.")

        inputs = tf.keras.Input(shape=model.input_shape[1:])
        x = base(inputs)
        conv_output = x  # output of the base model == out_relu features
        for layer in remaining_layers:
            x = layer(x)
        return tf.keras.Model(inputs, [conv_output, x])
    except Exception as exc:
        raise RuntimeError("Could not connect the Grad-CAM layer to the model.") from exc


def make_gradcam_heatmap(model, img_array, class_index):
    """Create a Grad-CAM heatmap with values in 0..1 for one class.

    img_array: preprocessed batch of shape (1, 384, 384, 3).
    class_index: output index of the class to explain.
    """
    target_layer, base = _find_target_layer(model)
    grad_model = _build_grad_model(model, target_layer, base)

    image_tensor = tf.cast(img_array, tf.float32)

    # Record gradients of the predicted class score for the feature maps.
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor, training=False)
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients could not be computed.")

    # Weight each feature map channel by the mean gradient (importance).
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Keep only positive influence (ReLU), then scale to 0..1.
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_value + tf.keras.backend.epsilon())

    return heatmap.numpy().astype(np.float32)


def overlay_gradcam(img_rgb, heatmap, alpha=0.45):
    """Blend a 0..1 heatmap (JET colours) on top of an RGB image."""
    height, width = img_rgb.shape[:2]
    heat = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)

    # OpenCV needs 0..255 uint8 for the colour map.
    heat_uint8 = np.uint8(np.clip(heat, 0, 1) * 255)
    coloured = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    coloured_rgb = cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)

    blended = (1 - alpha) * img_rgb.astype(np.float32) + alpha * coloured_rgb.astype(np.float32)
    return np.uint8(np.clip(blended, 0, 255))


def run_gradcam(model, img_rgb, img_array, class_index):
    """Make the Grad-CAM overlay for the predicted class.

    Returns (square_image, overlay_image), both RGB uint8 images for display:
    - square_image: the image in the model input view (letterboxed 384x384)
    - overlay_image: the same view with the Grad-CAM heatmap blended on top
    """
    heatmap = make_gradcam_heatmap(model, img_array, class_index)
    square_image = letterbox_resize(img_rgb, IMG_SIZE)
    overlay_image = overlay_gradcam(square_image, heatmap)
    return square_image, overlay_image
