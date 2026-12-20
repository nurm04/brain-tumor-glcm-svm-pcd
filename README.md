# Klasifikasi Jenis Tumor Otak pada Citra MRI (GLCM + SVM)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan citra MRI otak ke dalam 4 kelas (**Glioma**, **Meningioma**, **No Tumor / Normal**, dan **Pituitary**) menggunakan *preprocessing* citra, ekstraksi fitur tekstur **Gray-Level Co-occurrence Matrix (GLCM)**, dan algoritma **Support Vector Machine (SVM)**[cite: 8, 25, 28].

Tahapan implementasi mengacu pada jurnal:
- Febriyanti, Y. S., Aziz, O. Q., & Suhartono. (2026). *Pengaruh Orientasi Citra MRI pada Klasifikasi Tumor Otak Berbasis GLCM dan SVM*. JISKA (Jurnal Informatika Sunan Kalijaga), 11(2), 169–181[cite: 9].

## Dataset
Unduh dataset dari Kaggle:
- [Brain Tumor MRI Dataset (masoudnickparvar/brain-tumor-mri-dataset)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)[cite: 8]

Ekstrak ke folder projek sehingga strukturnya menjadi:

```text
projek-akhir/
├── app.py
├── predict_one.py
├── train_glcm_svm.py
├── model_glcm_svm.joblib
├── confusion_matrix_glcm_svm.png
├── requirements.txt
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/          # Opsional di lokal (tidak di-push ke GitHub)
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

## Instalasi
1. Masuk ke folder projek:
   ```powershell
   cd "C:\Users\Administrator\Documents\DATA LAMA\Nur Muhammad\Kuliah\Semester 7\Pengelolaan Citra Digital\Projek akhir"
   ```
2. Install dependensi:
   ```powershell
   pip install -r requirements.txt
   ```

## Cara Penggunaan

### 1. Menjalankan Aplikasi Streamlit
```powershell
streamlit run app.py
```
Buka `http://localhost:8501` di browser, unggah citra MRI (`.jpg`, `.jpeg`, atau `.png`), lalu klik **Klasifikasikan Citra**[cite: 24, 28].

### 2. Melatih Ulang Model (Opsional)
Jika ingin melatih ulang `model_glcm_svm.joblib` dengan konfigurasi 16 fitur GLCM (kuantisasi 16 level, jarak `d = 1`, 4 sudut `0°, 45°, 90°, 135°`, fitur `contrast, correlation, energy, homogeneity`, ukuran `256×256` dengan *cropping* & *padding*)[cite: 9, 25, 28]:
```powershell
python train_glcm_svm.py
```

### 3. Prediksi Satu Citra via CLI (Opsional)
```powershell
python predict_one.py
```

## Catatan Akademik
Prototipe ini dibuat untuk keperluan pembelajaran mata kuliah Pengolahan Citra Digital dan **bukan** alat diagnosis medis resmi[cite: 8, 28].