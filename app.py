from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from utils.inference import available_models, load_class_names, load_model, predict_probs

st.set_page_config(page_title="TransitVision AI", page_icon="🚦", layout="wide")

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
RESULTS_DIR = BASE / "results"
SAMPLES_DIR = BASE / "assets" / "sample_images"

EMOJI = {
    "Auto Rickshaws": "🛺", "Bikes": "🚲", "Cars": "🚗", "Motorcycles": "🏍️",
    "Planes": "✈️", "Ships": "🚢", "Trains": "🚆",
}

st.markdown("""
<style>
.hero {padding: 1.4rem 1.6rem; border-radius: 16px; color: white;
       background: linear-gradient(120deg, #1d4ed8, #0ea5e9);}
.hero h1 {margin: 0; font-size: 2rem;}
.hero p {margin: .3rem 0 0 0; opacity: .92;}
.pred {padding: 1.2rem; border-radius: 14px; background: rgba(14,165,233,.12);
       border: 1px solid rgba(14,165,233,.45); text-align: center;}
.pred h2 {margin: 0;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_class_names():
    return load_class_names(MODELS_DIR)


@st.cache_resource(show_spinner="Memuat model...", max_entries=1)
def get_model(name: str):
    # hanya satu model disimpan di memori pada satu waktu
    return load_model(MODELS_DIR, name)


class_names = get_class_names()
model_names = available_models(MODELS_DIR)

st.markdown(
    '<div class="hero"><h1>🚦 TransitVision AI</h1>'
    "<p>Klasifikasi jenis kendaraan dari gambar: Custom CNN, MobileNetV2, dan VGG16</p></div>",
    unsafe_allow_html=True,
)
st.write("")

tab_pred, tab_an, tab_about = st.tabs(["🔍 Prediksi", "📊 Model Analytics", "ℹ️ Tentang"])

with tab_pred:
    left, right = st.columns(2, gap="large")
    with left:
        model_name = st.selectbox("Model", model_names)
        source = st.radio("Sumber gambar", ["Unggah file", "Gambar contoh", "Kamera"], horizontal=True)
        file = None
        if source == "Unggah file":
            file = st.file_uploader("Pilih gambar kendaraan", type=["jpg", "jpeg", "png"])
        elif source == "Kamera":
            file = st.camera_input("Ambil foto kendaraan")
        else:
            samples = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if samples:
                file = st.selectbox("Pilih gambar contoh", samples, format_func=lambda p: p.name)
            else:
                st.info("Belum ada gambar contoh di assets/sample_images.")

    if file is not None:
        image = Image.open(file)
        probs = predict_probs(get_model(model_name), image)
        order = np.argsort(probs)[::-1]
        top, conf = class_names[order[0]], probs[order[0]]

        with left:
            st.image(image, caption="Gambar masukan", width="stretch")
        with right:
            st.markdown(
                f'<div class="pred"><h2>{EMOJI.get(top, "🚘")} {top}</h2>'
                f"<p>Keyakinan {model_name}: <b>{conf:.1%}</b></p></div>",
                unsafe_allow_html=True,
            )
            if conf < 0.6:
                st.warning("Keyakinan rendah. Gambar mungkin bukan salah satu dari 7 kelas, "
                           "atau objeknya kurang jelas.")
            st.subheader("Top 3 prediksi")
            for i in order[:3]:
                st.write(f"{EMOJI.get(class_names[i], '')} {class_names[i]}: {probs[i]:.1%}")
                st.progress(float(probs[i]))
            with st.expander("Probabilitas semua kelas"):
                st.bar_chart(pd.Series(probs, index=class_names))
    else:
        with right:
            st.info("Pilih atau unggah gambar kendaraan untuk melihat prediksi.")

with tab_an:
    st.subheader("Perbandingan model (data uji)")
    csv = RESULTS_DIR / "model_comparison.csv"
    if csv.exists():
        df = pd.read_csv(csv, index_col=0)
        st.dataframe(df)
        metric_cols = [c for c in ["accuracy", "precision_macro", "recall_macro", "f1_macro"] if c in df.columns]
        if metric_cols:
            st.bar_chart(df[metric_cols])
    else:
        st.info("results/model_comparison.csv belum tersedia.")

    for slug, title in [("mobilenetv2", "MobileNetV2"), ("vgg16", "VGG16"), ("custom_cnn", "Custom CNN")]:
        cm = RESULTS_DIR / f"confusion_matrix_{slug}.png"
        tc = RESULTS_DIR / f"training_curves_{slug}.png"
        if cm.exists() or tc.exists():
            with st.expander(f"Detail {title}"):
                if tc.exists():
                    st.image(str(tc), caption=f"Kurva pelatihan {title}")
                if cm.exists():
                    st.image(str(cm), caption=f"Confusion matrix {title}")

with tab_about:
    st.markdown("""
**Kelas yang dikenali:** Auto Rickshaws, Bikes, Cars, Motorcycles, Planes, Ships, Trains.

**Dataset:** Vehicle Image Classification (Kaggle, mohamedmaher5).

**Model:** Custom CNN (baseline), MobileNetV2 dan VGG16 (transfer learning dengan fine-tuning).

**Keterbatasan:** model hanya mengenal 7 kelas di atas dan dilatih pada foto dengan latar relatif bersih.
""")
