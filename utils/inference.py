"""Fungsi bantu untuk memuat model dan melakukan prediksi."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

# nama tampilan -> nama file di folder models/
MODEL_FILES = {
    "MobileNetV2": "mobilenetv2_final.keras",
    "Custom CNN": "custom_cnn.keras",
}


def load_class_names(models_dir: Path):
    return json.loads((models_dir / "class_names.json").read_text())


def load_models(models_dir: Path):
    """Muat semua model yang file-nya tersedia."""
    import tensorflow as tf

    loaded = {}
    for name, fname in MODEL_FILES.items():
        path = models_dir / fname
        if path.exists():
            loaded[name] = tf.keras.models.load_model(path, compile=False)
    return loaded


def predict_probs(model, image: Image.Image) -> np.ndarray:
    """Kedua model sudah memuat augmentasi dan normalisasi di dalamnya,
    sehingga input cukup berupa piksel 0..255 berukuran 224x224."""
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)
    return model.predict(arr, verbose=0)[0]
