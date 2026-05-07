import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image



def process_image(image: np.ndarray, image_size: int = 224) -> np.ndarray:
    """Resize and normalize an image array for inference."""
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    image_tensor = tf.image.resize(image_tensor, (image_size, image_size))
    image_tensor = tf.clip_by_value(image_tensor / 255.0, 0.0, 1.0)
    return image_tensor.numpy()


def load_model(model_path: str):
    """Load a saved Keras model that may include TensorFlow Hub layers."""
    return tf.keras.models.load_model(
        model_path,
        custom_objects={"KerasLayer": hub.KerasLayer},
    )


def load_category_names(category_names_path: Optional[str]) -> Dict[str, str]:
    """Load label to name mapping from JSON."""
    if category_names_path is None:
        return {}
    with Path(category_names_path).open("r", encoding="utf-8") as file:
        return json.load(file)


def predict(image_path: str, model, top_k: int = 5) -> Tuple[np.ndarray, List[str]]:
    """Return top-k probabilities and class labels for an input image."""
    image = Image.open(image_path).convert("RGB")
    image_array = np.asarray(image)
    processed_image = process_image(image_array)
    image_batch = np.expand_dims(processed_image, axis=0)

    predictions = model.predict(image_batch, verbose=0)[0]
    k = min(top_k, predictions.shape[0])
    probabilities, labels = tf.math.top_k(predictions, k=k)
    classes = [str(label) for label in labels.numpy()]
    return probabilities.numpy(), classes
