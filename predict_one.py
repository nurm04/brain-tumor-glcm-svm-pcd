from pathlib import Path
import joblib
from train_glcm_svm import CLASSES, extract_glcm_features

BASE_DIR = Path(
    r"C:\Users\Administrator\Documents\DATA LAMA\Nur Muhammad\Kuliah\Semester 7\Pengelolaan Citra Digital\Projek akhir"
)
MODEL_PATH = BASE_DIR / "model_glcm_svm.joblib"

# Ganti path ini dengan salah satu gambar MRI yang ingin diuji
SAMPLE_IMAGE = (
    BASE_DIR / "Testing" / "glioma" / "Te-gl_1.jpg"
)  # sesuaikan nama file jika berbeda

model = joblib.load(MODEL_PATH)
feat = extract_glcm_features(SAMPLE_IMAGE)

if feat is None:
  print("Gagal membaca gambar.")
else:
  pred_idx = model.predict([feat])[0]
  print(f"File       : {SAMPLE_IMAGE.name}")
  print(f"Prediksi   : {CLASSES[pred_idx]}")