"""Fungsi bantu untuk memuat model dan melakukan prediksi."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

# nama tampilan -> nama file di folder models/ (urutan = urutan di menu)
MODEL_FILES = {
    "MobileNetV2": "mobilenetv2_final.keras",
    "VGG16": "vgg16_final.keras",
    "Custom CNN": "custom_cnn.keras",
}


def load_class_names(models_dir: Path):
    return json.loads((models_dir / "class_names.json").read_text())


def available_models(models_dir: Path):
    """Nama model yang file-nya tersedia."""
    return [name for name, fname in MODEL_FILES.items() if (models_dir / fname).exists()]


def load_model(models_dir: Path, name: str):
    """Muat satu model saja (menghemat memori di server)."""
    import tensorflow as tf

    return tf.keras.models.load_model(models_dir / MODEL_FILES[name], compile=False)


def predict_probs(model, image: Image.Image) -> np.ndarray:
    """Semua model sudah memuat augmentasi dan preprocessing di dalamnya,
    sehingga input cukup berupa piksel 0..255 berukuran 224x224."""
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)
    return model.predict(arr, verbose=0)[0]
