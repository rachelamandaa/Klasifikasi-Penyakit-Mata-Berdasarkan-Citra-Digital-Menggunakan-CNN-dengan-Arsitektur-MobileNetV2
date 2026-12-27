# 👁️ EyeScan: Klasifikasi Penyakit Mata Berdasarkan Citra Digital

**Klasifikasi Penyakit Mata Berdasarkan Citra Digital Menggunakan Convolutional Neural Network dengan Arsitektur MobileNetV2**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](LINK_LIVE_DEMO)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-orange)
![Akurasi terbaik](https://img.shields.io/badge/Akurasi%20terbaik-89.56%25-brightgreen)
![Kelas](https://img.shields.io/badge/Kelas-4-purple)

> **Live demo:** LINK_LIVE_DEMO

| | |
|---|---|
| **Nama** | Rachel Amanda Fausta |
| **NIM** | 202310370311386 |
| **Mata kuliah** | Machine Learning (Ujian Akhir Praktikum) |
| **Institusi** | Laboratorium Informatika, Universitas Muhammadiyah Malang |

---

## 📋 Daftar Isi
- [Deskripsi Proyek](#-deskripsi-proyek)
- [Dataset](#-dataset)
- [Model yang Digunakan](#-model-yang-digunakan)
- [Hasil dan Analisis](#-hasil-dan-analisis)
- [Fitur Aplikasi Web](#-fitur-aplikasi-web)
- [Instalasi dan Menjalankan Aplikasi](#-instalasi-dan-menjalankan-aplikasi)
- [Struktur Repository](#-struktur-repository)
- [Live Demo](#-live-demo)

---

## 🎯 Deskripsi Proyek

### Latar belakang
Katarak, glaukoma, dan retinopati diabetik termasuk penyebab utama gangguan penglihatan dan kebutaan. Ketiganya dapat terlihat pada **citra fundus**, yaitu foto bagian dalam mata (retina, *optic disc*, dan pembuluh darah). Pemeriksaan citra fundus secara manual membutuhkan dokter spesialis dan waktu, sehingga sistem klasifikasi otomatis berbasis *deep learning* dapat membantu proses skrining awal.

### Tujuan
1. Membangun model klasifikasi citra fundus ke dalam 4 kelas: **katarak, retinopati diabetik, glaukoma, dan normal**.
2. Menggunakan **MobileNetV2** sebagai model utama dan membandingkannya dengan **DenseNet121** sebagai model pembanding.
3. Menganalisis *trade-off* antara akurasi dan efisiensi kedua model.
4. Menerapkan **Grad-CAM** (*Explainable AI*) untuk melihat area citra yang menjadi dasar keputusan model.
5. Menyajikan model dalam **aplikasi web** yang dapat digunakan secara langsung.

---

## 📊 Dataset

| | |
|---|---|
| **Sumber** | [Kaggle: Eye Diseases Classification (gunavenkatdoddi)](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) |
| **Jumlah citra** | 4.217 citra (4.213 setelah duplikat dihapus) |
| **Kelas** | 4: `cataract`, `diabetic_retinopathy`, `glaucoma`, `normal` |
| **Format** | JPG, JPEG, PNG dengan ukuran bervariasi, di-*resize* ke 224×224 |

### Distribusi dan pembagian data
Data dibagi secara *stratified* dengan rasio **70:15:15** (latih : validasi : uji).

| Kelas | Latih | Validasi | Uji | Total |
|---|---|---|---|---|
| Katarak | 725 | 155 | 156 | 1.036 |
| Retinopati diabetik | 769 | 165 | 164 | 1.098 |
| Glaukoma | 703 | 151 | 151 | 1.005 |
| Normal | 752 | 161 | 161 | 1.074 |
| **Total** | **2.949** | **632** | **632** | **4.213** |

![Distribusi kelas](assets/distribusi_kelas.png)
![Contoh citra](assets/contoh_citra.png)

### Preprocessing
- **Pembersihan duplikat:** citra identik dicek menggunakan hash MD5. Ditemukan 4 citra duplikat; 2 di antaranya memiliki label berbeda (bertentangan) sehingga dibuang, dan duplikat dalam kelas yang sama disisakan satu. Langkah ini mencegah *data leakage* antara data latih dan uji.
- **Resize** ke 224×224 piksel.
- **Normalisasi** dilakukan di dalam model, sesuai kebutuhan masing-masing arsitektur.
- **Augmentasi on-the-fly** khusus data latih: flip horizontal, rotasi (±5%), zoom (±10%), kontras (±10%), dan kecerahan (±10%). Augmentasi tidak menambah jumlah file dataset, sehingga tetap di bawah batas rasio 1:4.

![Contoh augmentasi](assets/contoh_augmentasi.png)

---

## 🏗️ Model yang Digunakan

Kedua model memakai **transfer learning** dari bobot ImageNet dengan *head* klasifikasi yang sama agar perbandingannya adil:

```
Input (224×224×3, rentang 0-255)
   ↓
Preprocessing (di dalam model)
   ↓
Base model pretrained (MobileNetV2 / DenseNet121, tanpa top)
   ↓
GlobalAveragePooling2D → Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3)
   ↓
Dense(4, Softmax)
```

### 1️⃣ MobileNetV2 (model utama)
- Arsitektur ringan berbasis *depthwise separable convolution* dan *inverted residual block*, dirancang untuk perangkat dengan sumber daya terbatas.
- Preprocessing: skala piksel ke rentang [-1, 1].
- **2,59 juta parameter**, ukuran file model **10,9 MB**.

### 2️⃣ DenseNet121 (model pembanding)
- Setiap layer terhubung ke semua layer sesudahnya dalam satu *dense block*, sehingga fitur dipakai ulang secara efisien dan aliran gradien lebih lancar.
- Preprocessing: skala piksel ke [0, 1] lalu normalisasi mean/std ImageNet.
- **7,30 juta parameter**, ukuran file model **30,7 MB**.

### Strategi training
| Tahap | Keterangan | Learning rate | Epoch maks. |
|---|---|---|---|
| 1. *Feature extraction* | Seluruh base model dibekukan, hanya *head* yang dilatih | 1e-3 | 15 |
| 2. *Fine-tuning* | Layer teratas base model dibuka (MobileNetV2: 80 layer, DenseNet121: 150 layer); BatchNormalization tetap dibekukan | 1e-5 | 30 |

Konfigurasi lain: optimizer Adam, loss *sparse categorical crossentropy*, batch size 32, EarlyStopping (patience 6, `restore_best_weights`), dan ReduceLROnPlateau (faktor 0,3, patience 2). Training dijalankan di Google Colab dengan GPU T4.

### Peningkatan akurasi yang dicoba
| Percobaan | Perubahan |
|---|---|
| Percobaan 1 | Fine-tuning 15 epoch, layer dibuka MobileNetV2 50 / DenseNet121 100 |
| Percobaan 2 | Fine-tuning 30 epoch, layer dibuka MobileNetV2 80 / DenseNet121 150, ditambah **TTA** dan **ensemble** |

- **TTA (Test-Time Augmentation):** setiap citra uji diprediksi dalam versi asli dan versi dibalik horizontal, lalu probabilitasnya dirata-rata.
- **Ensemble:** probabilitas MobileNetV2 dan DenseNet121 dirata-rata.

---

## 📈 Hasil dan Analisis

### Perbandingan model pada data uji (632 citra)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Parameter | Ukuran file | Waktu training |
|---|---|---|---|---|---|---|---|
| **MobileNetV2** | 85,92% | 0,8642 | 0,8567 | 0,8567 | 2,59 juta | 10,9 MB | 19,0 menit |
| **DenseNet121** | **89,56%** | **0,8985** | **0,8927** | **0,8920** | 7,30 juta | 30,7 MB | 32,1 menit |
| MobileNetV2 + TTA | 85,28% | 0,8572 | 0,8505 | 0,8507 | 2,59 juta | 10,9 MB | 19,0 menit |
| DenseNet121 + TTA | 89,56% | 0,8968 | 0,8927 | 0,8919 | 7,30 juta | 30,7 MB | 32,1 menit |
| Ensemble + TTA | 89,08% | 0,8944 | 0,8879 | 0,8874 | 9,89 juta | 41,6 MB | 51,0 menit |

Waktu prediksi satu citra di CPU (2 core, tanpa GPU): MobileNetV2 sekitar **130 ms**, DenseNet121 sekitar **360 ms** (≈2,8× lebih lambat).

### Percobaan 1 vs Percobaan 2

| Model | Percobaan 1 | Percobaan 2 | Perubahan |
|---|---|---|---|
| MobileNetV2 | 85,60% | 85,92% | +0,32 poin |
| DenseNet121 | 85,44% | 89,56% | **+4,12 poin** |

![Riwayat percobaan](assets/riwayat_percobaan.png)

### Performa per kelas (F1-score)

| Kelas | MobileNetV2 | DenseNet121 | Ensemble + TTA |
|---|---|---|---|
| Katarak | 0,907 | 0,917 | 0,917 |
| Retinopati diabetik | 0,929 | **0,973** | 0,967 |
| Glaukoma | 0,782 | 0,809 | 0,804 |
| Normal | 0,809 | 0,870 | 0,861 |

![F1 per kelas](assets/f1_per_kelas.png)

### Confusion matrix
![Confusion matrix](assets/confusion_matrix.png)

### Grafik akurasi dan loss
Garis putus-putus menandai awal tahap *fine-tuning*.

![MobileNetV2](assets/MobileNetV2_akurasi_loss.png)
![DenseNet121](assets/DenseNet121_akurasi_loss.png)

### Grad-CAM
![Grad-CAM](assets/gradcam.png)

### Analisis
1. **DenseNet121 paling akurat (89,56%), MobileNetV2 paling efisien.** DenseNet121 unggul 3,64 poin akurasi, tetapi memiliki parameter 2,8× lebih banyak, ukuran file 2,8× lebih besar, waktu training 1,7× lebih lama, dan prediksi di CPU sekitar 2,8× lebih lambat. MobileNetV2 tetap menjadi pilihan yang masuk akal bila aplikasi harus berjalan di perangkat atau server dengan sumber daya terbatas, sedangkan DenseNet121 lebih tepat bila akurasi menjadi prioritas.
2. **Fine-tuning lebih dalam paling menguntungkan DenseNet121.** Pada percobaan 2, akurasi DenseNet121 naik 4,12 poin, sedangkan MobileNetV2 hanya naik 0,32 poin. Kapasitas DenseNet121 yang lebih besar membuatnya mampu mempelajari ciri citra fundus yang lebih detail ketika lebih banyak layer dibuka. MobileNetV2 dengan kapasitas lebih kecil tampaknya sudah mendekati batas kemampuannya pada dataset ini.
3. **TTA dan ensemble tidak meningkatkan akurasi.** Kemungkinan karena flip horizontal sudah dipakai saat augmentasi training, sehingga model sudah terbiasa dengan citra yang dibalik dan TTA tidak memberi informasi baru. Ensemble (89,08%) sedikit di bawah DenseNet121 sendirian karena prediksi MobileNetV2 yang lebih lemah ikut menurunkan hasil gabungan.
4. **Glaukoma adalah kelas tersulit.** Recall glaukoma hanya 70% (MobileNetV2) dan 73% (DenseNet121); sebagian besar kesalahan terjadi karena glaukoma diprediksi sebagai normal (32 dan 29 citra). Perbedaan glaukoma dan mata normal hanya terletak pada ukuran cekungan *optic disc* yang halus. Sebaliknya, retinopati diabetik paling mudah dikenali (DenseNet121 benar 163 dari 164 citra) karena cirinya (perdarahan, eksudat) terlihat jelas.
5. **Overfitting.** MobileNetV2 menunjukkan sedikit overfitting (akurasi latih ±90% vs validasi ±87%), sedangkan kurva latih dan validasi DenseNet121 hampir berimpit sehingga generalisasinya lebih baik.
6. **Grad-CAM masuk akal secara medis.** Pada citra glaukoma, kedua model fokus pada *optic disc*, yaitu area yang memang dipakai dokter untuk mendiagnosis glaukoma. Hal ini menunjukkan model belajar dari ciri yang relevan, bukan dari latar belakang citra.

---

## ✨ Fitur Aplikasi Web

Aplikasi dibuat dengan **Streamlit** dan di-deploy di **Streamlit Community Cloud**.

- **Klasifikasi:** unggah citra fundus atau pilih contoh citra dari data uji, lalu lihat kelas prediksi, tingkat keyakinan, grafik probabilitas semua kelas, dan penjelasan singkat penyakitnya.
- **Grad-CAM (XAI):** heatmap area yang paling memengaruhi keputusan model, dengan intensitas yang bisa diatur.
- **Pilihan model:** MobileNetV2, DenseNet121, atau **bandingkan keduanya** berdampingan, termasuk keterangan apakah kedua model memberikan prediksi yang sama.
- **Klasifikasi batch:** klasifikasi beberapa citra sekaligus, ringkasan jumlah per kelas, dan unduh hasil dalam format CSV.
- **Evaluasi model:** tabel metrik, confusion matrix, kurva pelatihan, F1 per kelas, riwayat percobaan, dan contoh kesalahan klasifikasi.
- **Peringatan keyakinan rendah:** muncul bila keyakinan model di bawah 60%.

---

## 🚀 Instalasi dan Menjalankan Aplikasi

### Prasyarat
- Python 3.10–3.13
- Git

### 1. Clone repository
```bash
git clone https://github.com/rachelamandaa/uap-klasifikasi-penyakit-mata.git
cd uap-klasifikasi-penyakit-mata
```

### 2. Install dependency

**Menggunakan PDM:**
```bash
pip install pdm
pdm install
```

**Atau menggunakan pip:**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Jalankan aplikasi
```bash
# dengan PDM
pdm run start

# atau langsung
streamlit run app.py
```
Aplikasi akan terbuka di `http://localhost:8501`.

### 4. Melatih ulang model (opsional)
Buka `notebook/UAP_ML_Klasifikasi_Penyakit_Mata.ipynb` di Google Colab, aktifkan GPU T4, lalu jalankan semua sel. Dataset diunduh otomatis dari Kaggle melalui `kagglehub`.

---

## 📁 Struktur Repository

```
uap-klasifikasi-penyakit-mata/
├── app.py                  # aplikasi web Streamlit (tampilan)
├── core.py                 # logika model: load, preprocessing, prediksi, Grad-CAM
├── models/
│   ├── mobilenetv2.keras   # model utama
│   ├── densenet121.keras   # model pembanding
│   ├── metadata.json       # nama kelas, layer Grad-CAM, metrik evaluasi
│   └── *_history.json      # riwayat training
├── notebook/
│   └── UAP_ML_Klasifikasi_Penyakit_Mata.ipynb   # training & evaluasi (Colab)
├── assets/                 # grafik, confusion matrix, Grad-CAM, tabel CSV
├── examples/               # contoh citra uji untuk dicoba di web
├── .streamlit/config.toml  # tema aplikasi
├── requirements.txt        # dependency (pip / Streamlit Cloud)
├── pyproject.toml          # dependency (PDM)
└── README.md
```

---

## 🌐 Live Demo

**Coba aplikasinya di sini:** LINK_LIVE_DEMO

---

## ⚠️ Disclaimer
Aplikasi ini merupakan proyek akademik dan **bukan alat diagnosis medis**. Hasil prediksi tidak menggantikan pemeriksaan oleh dokter spesialis mata.

## 📚 Referensi
- Dataset: [Eye Diseases Classification, Kaggle](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
- Sandler, M., dkk. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- Huang, G., dkk. (2017). *Densely Connected Convolutional Networks*. CVPR.
- Selvaraju, R. R., dkk. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
