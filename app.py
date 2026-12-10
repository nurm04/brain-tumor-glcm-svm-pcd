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

IMG_SIZE = (128, 128)
DISTANCES = [1, 2]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPERTIES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
]

# Color Palette (3 Warna: 1 Utama + 2 Pendukung)
# Utama     : Cyan / Sky (#0EA5E9 / #38BDF8)
# Pendukung 1: Slate Surface (#1E293B / #94A3B8)
# Pendukung 2: Emerald Accent (#10B981)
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

        /* Sembunyikan navbar / header & toolbar Streamlit */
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

        /* Tombol utama selaras dengan warna utama */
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

        /* Progress bar selaras dengan warna utama */
        .stProgress > div > div > div > div {
            background-color: var(--color-primary) !important;
        }

        /* Expander selaras dengan warna pendukung 1 */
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


def preprocess_and_extract(image_rgb: np.ndarray):
  gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
  resized = cv2.resize(gray, IMG_SIZE, interpolation=cv2.INTER_AREA)
  filtered = cv2.GaussianBlur(resized, (3, 3), 0)
  quantized = (filtered // 8).astype(np.uint8)

  glcm = graycomatrix(
      quantized,
      distances=DISTANCES,
      angles=ANGLES,
      levels=32,
      symmetric=True,
      normed=True,
  )

  features = []
  for prop in PROPERTIES:
    vals = graycoprops(glcm, prop)
    features.append(np.mean(vals))
    features.append(np.std(vals))

  preview_quantized = (quantized * (255 // 31)).astype(np.uint8)
  return np.array(features, dtype=np.float64), preview_quantized


st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">Pengolahan Citra Digital • GLCM + SVM</div>
        <div class="hero-title">Klasifikasi Jenis Tumor Otak pada Citra MRI</div>
        <div class="hero-sub">
            Ekstraksi 12 fitur statistik tekstur GLCM (<i>contrast, dissimilarity, homogeneity, energy, correlation, ASM</i>)
            dan klasifikasi 4 kelas MRI menggunakan Support Vector Machine (RBF).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
  st.error(
      f"File model `{MODEL_PATH.name}` tidak ditemukan di `{BASE_DIR}`. "
      "Pastikan file model sudah ada di folder yang sama dengan `app.py`."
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
  run_btn = st.button(
      "Klasifikasikan Citra", type="primary", use_container_width=True
  )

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
      feat, preview_img = preprocess_and_extract(image_rgb)
      probs = model.predict_proba([feat])[0]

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
          "Tahapan Preprocessing Citra (Grayscale + Gaussian Blur + Quantized 32-Level)",
          expanded=False,
      ):
        st.image(
            preview_img,
            caption="Citra Hasil Preprocessing (128×128, Quantized 32-Level)",
            use_container_width=True,
        )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

with st.expander(
    "Evaluasi Model pada Data Testing (Akurasi: 76,31% | 1.600 Citra)",
    expanded=False,
):
  cm_col, info_col = st.columns([6, 6], gap="large")
  with cm_col:
    if CM_IMAGE_PATH.exists():
      st.image(
          str(CM_IMAGE_PATH),
          caption="Confusion Matrix Data Testing (1.600 Citra)",
          use_container_width=True,
      )
    else:
      st.warning(
          "File `confusion_matrix_glcm_svm.png` belum ada di folder projek."
      )

  with info_col:
    st.markdown(
        """
        **Ringkasan & Analisis Evaluasi**
        - **Dataset Uji:** 1.600 citra MRI (400 per kelas) dari total 5.600 citra *training*.
        - **Akurasi Keseluruhan:** **76,31%** menggunakan 12 fitur statistik GLCM + SVM (RBF).
        - **Performa Tertinggi:** Kelas **No Tumor (Normal)** mencapai *recall* **96,00%** (384/400 benar), diikuti **Pituitary** (*F1-score* **0,8264**).
        - **Tantangan Klasifikasi:** Kelas **Glioma** (*F1* **0,6611**) dan **Meningioma** (*F1* **0,6727**) relatif lebih sering tertukar karena kesamaan pola tekstur lokal citra MRI.
        """
    )