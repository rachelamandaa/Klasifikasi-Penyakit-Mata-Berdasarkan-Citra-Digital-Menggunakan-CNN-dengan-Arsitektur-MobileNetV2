"""Logika inti: memuat model, preprocessing, prediksi, dan Grad-CAM.

Dipisah dari app.py supaya tampilan (Streamlit) dan logika model tidak tercampur.
"""

import io
import json
import time
from pathlib import Path

import cv2
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"
EXAMPLE_DIR = ROOT / "examples"

METADATA = json.loads((MODEL_DIR / "metadata.json").read_text())
CLASS_NAMES = METADATA["class_names"]
IMG_SIZE = METADATA["img_size"]

MODEL_NAMES = list(METADATA["models"].keys())  # ["MobileNetV2", "DenseNet121"]

CLASS_INFO = {
    "cataract": {
        "label": "Katarak",
        "color": "#A86B14",
        "desc": "Lensa mata menjadi keruh sehingga cahaya tidak dapat masuk dengan jelas ke retina "
                "dan penglihatan terasa kabur atau berkabut.",
        "ciri": "Citra fundus tampak buram, pucat, atau berkabut; detail pembuluh darah sulit terlihat.",
    },
    "diabetic_retinopathy": {
        "label": "Retinopati Diabetik",
        "color": "#B03A2E",
        "desc": "Kerusakan pembuluh darah kecil di retina akibat kadar gula darah tinggi dalam waktu lama "
                "pada penderita diabetes.",
        "ciri": "Bercak perdarahan, titik mikroaneurisma, eksudat kekuningan, atau pembuluh darah baru yang abnormal.",
    },
    "glaucoma": {
        "label": "Glaukoma",
        "color": "#5B4B8A",
        "desc": "Kerusakan saraf optik yang sering berkaitan dengan tekanan bola mata tinggi dan dapat "
                "menyebabkan penyempitan lapang pandang.",
        "ciri": "Cekungan (cup) pada optic disc membesar dibanding diskusnya; tepi diskus menipis.",
    },
    "normal": {
        "label": "Normal",
        "color": "#2F7D55",
        "desc": "Tidak terlihat tanda katarak, retinopati diabetik, maupun glaukoma pada citra fundus.",
        "ciri": "Optic disc, pembuluh darah, dan makula tampak wajar dan jelas.",
    },
}


def label_id(class_name: str) -> str:
    return CLASS_INFO[class_name]["label"]


def load_model(name: str) -> keras.Model:
    return keras.models.load_model(ROOT / METADATA["models"][name]["file"], compile=False)


def build_gradcam_model(model: keras.Model, name: str) -> keras.Model:
    last_conv = METADATA["models"][name]["last_conv_layer"]
    return keras.Model(model.inputs, [model.get_layer(last_conv).output, model.outputs[0]])


def read_image(data) -> np.ndarray:
    """Baca bytes/file gambar menjadi array RGB uint8 berukuran asli."""
    if hasattr(data, "read"):
        data = data.read()
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img)


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    """Resize ke 224x224 dengan cara yang sama seperti saat training (tf.image.resize bilinear).

    Normalisasi tidak dilakukan di sini karena sudah ada di dalam model.
    """
    x = tf.image.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    x = tf.cast(tf.clip_by_value(tf.round(x), 0, 255), tf.uint8)
    return x.numpy()


def predict(model: keras.Model, img_224: np.ndarray) -> tuple[np.ndarray, float]:
    """Kembalikan (probabilitas per kelas, waktu inferensi dalam ms)."""
    x = tf.convert_to_tensor(img_224[None].astype("float32"))
    t0 = time.perf_counter()
    prob = model(x, training=False).numpy()[0]
    return prob, (time.perf_counter() - t0) * 1000


def predict_batch(model: keras.Model, imgs_224: list[np.ndarray]) -> np.ndarray:
    x = np.stack(imgs_224).astype("float32")
    return model.predict(x, batch_size=16, verbose=0)


def gradcam(grad_model: keras.Model, img_224: np.ndarray, class_idx: int) -> np.ndarray:
    """Heatmap Grad-CAM 2D bernilai 0-1 untuk kelas class_idx."""
    x = tf.convert_to_tensor(img_224[None].astype("float32"))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x, training=False)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay_heatmap(img_224: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (citra + heatmap, heatmap berwarna)."""
    heat = cv2.resize(cam, (img_224.shape[1], img_224.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_224, 1 - alpha, heat, alpha, 0), heat


def list_examples() -> dict[str, Path]:
    if not EXAMPLE_DIR.exists():
        return {}
    files = sorted(p for p in EXAMPLE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return {p.stem.replace("contoh_", "").replace("_", " ").title(): p for p in files}


def model_file_mb(name: str) -> float:
    return (ROOT / METADATA["models"][name]["file"]).stat().st_size / 1e6
