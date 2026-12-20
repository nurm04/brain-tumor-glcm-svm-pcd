from pathlib import Path
import cv2
import joblib
import numpy as np
from skimage.feature import graycomatrix, graycoprops
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Tumor Otak MRI — GLCM + SVM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_glcm_svm.joblib"
CM_IMAGE_PATH = BASE_DIR / "confusion_matrix_glcm_svm.png"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor (Normal)",
    "pituitary": "Pituitary",
}

# Parameter disesuaikan dengan jurnal JISKA Vol. 11 No. 2 (2026)
IMG_SIZE = (256, 256)
LEVELS = 16
DISTANCES = [1]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPERTIES = ["contrast", "correlation", "energy", "homogeneity"]

# Color Palette (3 Warna: 1 Utama + 2 Pendukung)
st.markdown(
    """
    <style>
        :root {
            --color-primary: #0EA5E9;
            --color-primary-light: #38BDF8;
            --color-support-1: #1E293B;
            --color-support-border: #334155;
            --color-support-muted: #94A3B8;
            --color-support-2: #10B981;
        }

        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }

        .stApp {
            background-color: #0B1120;
            color: #F1F5F9;
        }

        .block-container {
            max-width: 1120px;
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem;
        }

        .hero-box {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.14), rgba(30, 41, 59, 0.72));
            border: 1px solid var(--color-support-border);
            border-left: 4px solid var(--color-primary);
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 20px;
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: var(--color-primary-light);
            background: rgba(14, 165, 233, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.28);
            border-radius: 999px;
            padding: 3px 10px;
            margin-bottom: 8px;
        }

        .hero-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 6px 0;
            line-height: 1.25;
        }

        .hero-sub {
            color: var(--color-support-muted);
            font-size: 0.94rem;
            margin: 0;
            line-height: 1.5;
        }

        .pred-card {
            background: var(--color-support-1);
            border: 1px solid var(--color-support-border);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }

        .pred-kicker {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--color-primary-light);
            font-weight: 700;
        }

        .pred-label {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 4px 0 8px 0;
        }

        .conf-pill {
            display: inline-block;
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--color-support-2);
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            border-radius: 8px;
            padding: 4px 10px;
        }

        .disclaimer {
            font-size: 0.83rem;
            color: var(--color-support-muted);
            border-top: 1px solid var(--color-support-border);
            padding-top: 10px;
            margin-top: 14px;
        }

        .stButton > button[kind="primary"] {
            background-color: var(--color-primary) !important;
            border: 1px solid var(--color-primary-light) !important;
            color: #06131E !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: var(--color-primary-light) !important;
        }

        .stProgress > div > div > div > div {
            background-color: var(--color-primary) !important;
        }

        [data-testid="stExpander"] {
            background-color: rgba(30, 41, 59, 0.55);
            border: 1px solid var(--color-support-border);
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_svm_model(path: Path):
    return joblib.load(path)


def crop_brain_region(gray: np.ndarray) -> np.ndarray:
    """Cropping area otak dengan thresholding dan bounding box."""
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return gray[y : y + h, x : x + w]


def resize_with_padding(img: np.ndarray, target_size=(256, 256)) -> np.ndarray:
    """Resize aspect-ratio preserving dengan padding hitam."""
    h, w = img.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def preprocess_and_extract(image_rgb: np.ndarray):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Cropping
    cropped = crop_brain_region(gray)

    # 2. Noise reduction (Gaussian Filter 3x3)
    filtered = cv2.GaussianBlur(cropped, (3, 3), 0)

    # 3. Resize 256x256 (aspect ratio preserving + padding hitam)
    resized = resize_with_padding(filtered, IMG_SIZE)

    # 4. Kuantisasi ke 16 level keabuan (0 - 15)
    quantized = (resized // 16).astype(np.uint8)

    # 5. GLCM: d = 1, sudut = 0, 45, 90, 135
    glcm = graycomatrix(
        quantized,
        distances=DISTANCES,
        angles=ANGLES,
        levels=LEVELS,
        symmetric=True,
        normed=True,
    )

    # 6. Ekstraksi 4 fitur × 4 sudut = 16 fitur
    features = []
    for prop in PROPERTIES:
        vals = graycoprops(glcm, prop)[0]  # 4 nilai untuk 4 sudut pada d=1
        features.extend(vals.tolist())

    preview_quantized = (quantized * (255 // (LEVELS - 1))).astype(np.uint8)
    stages = {
        "cropped": cropped,
        "filtered": filtered,
        "resized": resized,
        "quantized": preview_quantized,
    }
    return np.array(features, dtype=np.float64), stages


st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">Pengolahan Citra Digital • GLCM (16 Fitur) + SVM</div>
        <div class="hero-title">Klasifikasi Jenis Tumor Otak pada Citra MRI</div>
        <div class="hero-sub">
            Preprocessing (<i>cropping, Gaussian filter 3×3, resize 256×256</i>), ekstraksi 16 fitur tekstur GLCM
            (<i>contrast, correlation, energy, homogeneity</i> pada 4 sudut, d=1, 16 level), dan klasifikasi 4 kelas dengan SVM.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        f"File model `{MODEL_PATH.name}` tidak ditemukan di `{BASE_DIR}`. "
        "Pastikan file model yang sudah dilatih ulang (16 fitur GLCM) ada di folder yang sama dengan `app.py`."
    )
    st.stop()

model = load_svm_model(MODEL_PATH)

col_left, col_right = st.columns([5, 7], gap="large")

with col_left:
    uploaded_file = st.file_uploader(
        "Upload File Citra MRI (JPG / JPEG / PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )
    run_btn = st.button("Klasifikasikan Citra", type="primary", use_container_width=True)

    image_rgb = None
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.image(
                image_rgb,
                caption=f"Citra Terunggah: {uploaded_file.name}",
                use_container_width=True,
            )
        else:
            st.warning("Format file tidak dapat dibaca sebagai citra.")

with col_right:
    if image_rgb is None:
        st.markdown(
            """
            <div class="pred-card">
                <div class="pred-kicker">Menunggu Input Citra</div>
                <div style="color:#94A3B8; font-size:0.94rem; margin-top:6px;">
                    Unggah file citra MRI (JPG/PNG) pada panel di sebelah kiri untuk melihat hasil klasifikasi dan distribusi probabilitas.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if run_btn or uploaded_file is not None:
            feat, stages = preprocess_and_extract(image_rgb)
            try:
                probs = model.predict_proba([feat])[0]
            except ValueError as e:
                st.error(
                    "Jumlah fitur tidak cocok dengan model yang dimuat. "
                    "Latih ulang `model_glcm_svm.joblib` menggunakan 16 fitur GLCM sesuai jurnal."
                )
                st.stop()

            best_idx = int(np.argmax(probs))
            best_label = CLASS_LABELS[CLASSES[best_idx]]
            best_conf = probs[best_idx] * 100

            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-kicker">Hasil Prediksi Utama</div>
                    <div class="pred-label">{best_label}</div>
                    <span class="conf-pill">Tingkat Keyakinan: {best_conf:.2f}%</span>
                    <div class="disclaimer">
                        <b>Catatan Akademik:</b> Prototipe sistem klasifikasi Pengolahan Citra Digital (GLCM + SVM). Bukan alat diagnosis medis resmi.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Distribusi Probabilitas Kelas**")
            ranked = sorted(
                zip([CLASS_LABELS[c] for c in CLASSES], probs),
                key=lambda x: x[1],
                reverse=True,
            )
            for label_name, p in ranked:
                pct = float(p * 100)
                st.progress(min(max(float(p), 0.0), 1.0), text=f"{label_name} — {pct:.2f}%")

            with st.expander(
                "Tahapan Preprocessing Citra (Cropping → Gaussian Filter → Resize 256×256 → Quantized 16-Level)",
                expanded=False,
            ):
                p1, p2, p3, p4 = st.columns(4)
                p1.image(stages["cropped"], caption="1. Cropping", use_container_width=True)
                p2.image(stages["filtered"], caption="2. Gaussian 3×3", use_container_width=True)
                p3.image(stages["resized"], caption="3. Resize 256×256", use_container_width=True)
                p4.image(stages["quantized"], caption="4. 16-Level", use_container_width=True)

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

with st.expander("Evaluasi Model pada Data Testing", expanded=False):
    cm_col, info_col = st.columns([6, 6], gap="large")
    with cm_col:
        if CM_IMAGE_PATH.exists():
            st.image(
                str(CM_IMAGE_PATH),
                caption="Confusion Matrix Data Testing",
                use_container_width=True,
            )
        else:
            st.warning("File `confusion_matrix_glcm_svm.png` belum ada di folder projek.")

    with info_col:
        st.markdown(
            """
            **Konfigurasi Sesuai Jurnal (JISKA 2026)**
            - **Preprocessing:** *Cropping* (thresholding + bounding box) → Gaussian Filter `3×3` → *Resize* `256×256` (*aspect ratio* + padding hitam).
            - **Ekstraksi GLCM:** Kuantisasi **16 level**, jarak `d = 1`, sudut `0°, 45°, 90°, 135°`.
            - **Fitur (16 dimensi):** `contrast`, `correlation`, `energy`, dan `homogeneity` × 4 sudut.
            - **Model:** SVM dengan pendekatan *One-vs-All* dan evaluasi *confusion matrix*.
            """
        )