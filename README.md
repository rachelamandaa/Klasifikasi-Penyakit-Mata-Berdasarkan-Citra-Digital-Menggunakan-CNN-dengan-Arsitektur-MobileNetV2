# Klasifikasi Penyakit Mata Berdasarkan Citra Digital Menggunakan Convolutional Neural Network dengan Arsitektur MobileNetV2

Repositori ini berisi kode dan dokumentasi proyek **Ujian Akhir Praktikum (UAP) mata kuliah Machine Learning** tentang klasifikasi penyakit mata dari citra fundus retina menggunakan *Convolutional Neural Network* (CNN) dengan arsitektur **MobileNetV2** dan pendekatan *transfer learning*.

**Penulis:** Rachel Amanda Fausta
**NIM:** 202310370311386
**Mata Kuliah:** Machine Learning (UAP)

---

## Daftar Isi

- [Latar Belakang](#latar-belakang)
- [Tujuan Proyek](#tujuan-proyek)
- [Dataset](#dataset)
- [Metodologi](#metodologi)
- [Arsitektur Model](#arsitektur-model)
- [Struktur Repositori](#struktur-repositori)
- [Cara Menjalankan](#cara-menjalankan)
- [Evaluasi](#evaluasi)
- [Hasil](#hasil)
- [Referensi Utama](#referensi-utama)

---

## Latar Belakang

Penyakit mata seperti katarak, glaukoma, dan retinopati diabetik merupakan penyebab utama gangguan penglihatan hingga kebutaan. Diagnosis dini melalui pemeriksaan citra fundus retina sangat penting, tetapi proses pemeriksaan manual membutuhkan tenaga ahli dan waktu yang tidak sedikit.

*Deep learning*, khususnya CNN, mampu mengekstraksi fitur visual dari citra secara otomatis sehingga dapat membantu proses klasifikasi penyakit mata. MobileNetV2 dipilih karena arsitekturnya ringan (menggunakan *depthwise separable convolution* dan *inverted residual block*), sehingga efisien secara komputasi namun tetap memberikan akurasi yang kompetitif.

Proyek ini mengacu pada penelitian Melyani et al. (2025) yang membandingkan CNN, InceptionV3, DenseNet121, dan MobileNetV2 untuk klasifikasi citra penyakit mata.

## Tujuan Proyek

1. Membangun model klasifikasi penyakit mata berbasis citra fundus menggunakan CNN dengan arsitektur MobileNetV2.
2. Mengukur kinerja model menggunakan metrik *accuracy*, *precision*, *recall*, dan *F1-score*.
3. Membandingkan hasil yang diperoleh dengan penelitian acuan (Melyani et al., 2025).

## Dataset

Dataset yang digunakan adalah **Eye Diseases Classification** dari Kaggle (pengunggah: *gunavenkatdoddi*), sama dengan dataset pada penelitian acuan.

🔗 https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification

| No | Kelas                 | Label (folder)          | Jumlah Citra | Format File     |
|----|-----------------------|-------------------------|-------------:|-----------------|
| 1  | Normal                | `normal`                | 1.074        | .jpg            |
| 2  | Glaukoma              | `glaucoma`              | 1.007        | .jpg, .png      |
| 3  | Retinopati Diabetik   | `diabetic_retinopathy`  | 1.098        | .jpeg           |
| 4  | Katarak               | `cataract`              | 1.038        | .jpg, .png      |
|    | **Total**             |                         | **4.217**    |                 |

> Dataset tidak disertakan di repositori ini karena ukurannya. Silakan unduh langsung dari Kaggle.

## Metodologi

Alur pengerjaan secara garis besar:

```
Pengumpulan Data → Preprocessing → Pembagian Data → Augmentasi
      → Pelatihan Model (MobileNetV2) → Evaluasi → Analisis Hasil
```

### 1. Preprocessing

- Mengubah ukuran citra menjadi **224 × 224 piksel** (ukuran input MobileNetV2).
- Menyeragamkan format citra ke RGB (3 kanal).
- Normalisasi nilai piksel sesuai fungsi `preprocess_input` MobileNetV2 (rentang [-1, 1]).

### 2. Pembagian Data

Pembagian data menggunakan metode *holdout* bertahap, mengikuti Melyani et al. (2025):

1. Data dibagi **70 : 30** menjadi data latih awal dan data uji.
2. Data latih awal dibagi lagi **80 : 20** menjadi data latih dan data validasi.

| Subset    | Proporsi dari total | Perkiraan jumlah |
|-----------|--------------------:|-----------------:|
| Latih     | 56%                 | ± 2.361          |
| Validasi  | 14%                 | ± 591            |
| Uji       | 30%                 | ± 1.265          |

Pembagian dilakukan secara *stratified* agar proporsi setiap kelas tetap seimbang.

### 3. Augmentasi Data

Augmentasi hanya diterapkan pada data latih, misalnya:

- Rotasi acak
- *Horizontal flip*
- *Zoom* acak
- Pergeseran (*shift*) lebar dan tinggi

### 4. Pelatihan Model

- Pendekatan: *transfer learning* dengan bobot pralatih **ImageNet**.
- *Base model* MobileNetV2 dibekukan (*frozen*) pada tahap awal, kemudian dapat dilakukan *fine-tuning* pada beberapa lapisan akhir.
- *Optimizer*: Adam
- *Loss function*: *Categorical Cross-Entropy*
- *Callback*: `EarlyStopping` dan `ModelCheckpoint` (opsional `ReduceLROnPlateau`)

> Nilai *hyperparameter* (learning rate, batch size, jumlah epoch) disesuaikan dengan penelitian acuan dan dicatat pada notebook.

## Arsitektur Model

```
Input (224 × 224 × 3)
        │
MobileNetV2 (pretrained ImageNet, include_top=False)
        │
GlobalAveragePooling2D
        │
Dense (ReLU)
        │
Dropout
        │
Dense (4, Softmax)  →  normal | glaucoma | diabetic_retinopathy | cataract
```

Keunggulan MobileNetV2:

- **Depthwise separable convolution** — mengurangi jumlah parameter dan komputasi.
- **Inverted residual block** dengan **linear bottleneck** — menjaga informasi fitur tetap optimal pada model yang ringan.
- Cocok untuk implementasi di perangkat dengan sumber daya terbatas (mis. aplikasi mobile).

## Struktur Repositori

```
.
├── README.md
├── notebooks/
│   └── klasifikasi_penyakit_mata_mobilenetv2.ipynb   # notebook utama (Google Colab)
├── dataset/                                         # tidak di-upload, unduh dari Kaggle
│   ├── cataract/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   └── normal/
├── models/
│   └── mobilenetv2_best.h5                          # model hasil pelatihan terbaik
├── results/
│   ├── confusion_matrix.png
│   ├── accuracy_loss_curve.png
│   └── classification_report.txt
└── requirements.txt
```

## Cara Menjalankan

### Menggunakan Google Colab (disarankan)

1. Buka notebook `notebooks/klasifikasi_penyakit_mata_mobilenetv2.ipynb` di Google Colab.
2. Aktifkan GPU: **Runtime → Change runtime type → GPU**.
3. Unduh dataset dari Kaggle (via Kaggle API atau upload ke Google Drive):

   ```bash
   pip install kaggle
   kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification
   unzip eye-diseases-classification.zip -d dataset
   ```

4. Jalankan seluruh sel notebook secara berurutan.

### Menjalankan secara lokal

```bash
git clone <url-repositori>
cd <nama-folder>
pip install -r requirements.txt
jupyter notebook
```

### Kebutuhan Library

```
tensorflow>=2.12
numpy
pandas
matplotlib
seaborn
scikit-learn
opencv-python
pillow
```

## Evaluasi

Model dievaluasi pada data uji menggunakan:

- **Confusion Matrix**
- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)

Selain itu, ditampilkan grafik *accuracy* dan *loss* pada data latih dan validasi untuk setiap epoch untuk melihat indikasi *overfitting* atau *underfitting*.

## Hasil

> Bagian ini akan diperbarui setelah pelatihan model selesai.

| Kelas               | Precision | Recall | F1-Score |
|---------------------|:---------:|:------:|:--------:|
| Normal              | -         | -      | -        |
| Glaukoma            | -         | -      | -        |
| Retinopati Diabetik | -         | -      | -        |
| Katarak             | -         | -      | -        |
| **Akurasi Total**   |           |        | **-**    |

Perbandingan dengan penelitian acuan:

| Penelitian                    | Model       | Akurasi |
|-------------------------------|-------------|:-------:|
| Melyani et al. (2025)         | MobileNetV2 | -       |
| Proyek UAP ini                | MobileNetV2 | -       |

## Referensi Utama

Melyani, et al. (2025). *Analysis Comparison Classification Image Disease Eye Using the CNN Algorithm, Inception V3, DenseNet 121 and MobileNet V2*. **PREDATECS**, 3(1).

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

---

© 2026 Rachel Amanda Fausta — UAP Machine Learning
