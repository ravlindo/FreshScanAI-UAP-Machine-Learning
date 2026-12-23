# 🍊 FreshScan AI

**Klasifikasi kesegaran apel, pisang, dan jeruk dari foto atau kamera, dengan Custom CNN, EfficientNetB0, dan Grad-CAM.**

Proyek UAP Machine Learning · Kategori Agriculture (data citra)

**Live demo:** _diisi setelah deploy berhasil_

## Tampilan prediksi

![Deteksi multi-buah: tiga jeruk terdeteksi segar](docs/tampilan-multi-fruit.png)

Contoh mode Multi-Fruit: tiga jeruk ditemukan oleh YOLO11n, lalu masing-masing dinilai segar.

## Fitur

- Analisis satu buah dengan perbandingan dua model dan probabilitas enam kelas
- Deteksi banyak buah dalam satu foto (YOLO11n)
- Unggah foto atau pakai kamera, termasuk auto-scan
- Grad-CAM untuk melihat area yang memengaruhi prediksi
- Riwayat analisis dan ekspor CSV
- Halaman evaluasi: metrik, confusion matrix, dan kurva training

## Cara kerja

```
Foto → YOLO11n (cari buah) → potong tiap buah → CNN + EfficientNetB0 → segar / busuk / perlu tinjau
```

Pada mode Multi-Fruit, status **perlu tinjau** muncul jika kedua model berbeda pendapat tentang kondisi buah atau confidence di bawah ambang.

## Dataset

[Fruits fresh and rotten for classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (Kaggle). Enam kelas: apel, pisang, dan jeruk, masing-masing segar dan busuk. Dataset tidak disertakan di repository.

## Model dan evaluasi

| Model | Keterangan |
|---|---|
| Custom CNN | Dilatih dari awal |
| EfficientNetB0 | Transfer learning dari ImageNet |

Metrik lengkap ada di [`artifacts/comparison_table.csv`](artifacts/comparison_table.csv).

| Custom CNN | EfficientNetB0 |
|---|---|
| ![Confusion matrix CNN](artifacts/cnn_confusion.png) | ![Confusion matrix EfficientNetB0](artifacts/efficientnet_confusion.png) |
| ![Kurva training CNN](artifacts/cnn_curves.png) | ![Kurva training EfficientNetB0](artifacts/efficientnet_curves.png) |

## Menjalankan di komputer

Membutuhkan Python 3.11 dan PDM.

```bash
git clone https://github.com/ravlindo/FreshScanAI-UAP-Machine-Learning.git
cd FreshScanAI-UAP-Machine-Learning
pdm install
pdm run streamlit run streamlit_app.py
```

Versi Flask tetap bisa dijalankan dengan `pdm run python app.py`.

Untuk melatih ulang, taruh dataset di folder `data/`, lalu:

```bash
pdm run python train.py --data data --epochs 15 --batch 32 --size 224
```

## Struktur proyek

```
├── streamlit_app.py   # aplikasi Streamlit
├── st_ui/             # penghubung UI dengan Streamlit
├── app.py             # route Flask
├── train.py           # training dan evaluasi
├── freshscan/         # data, model, inferensi, deteksi
├── templates/ static/ # tampilan web
├── artifacts/         # model dan hasil evaluasi
└── tests/             # pengujian
```

## Keterbatasan

- Hanya untuk apel, pisang, dan jeruk.
- Buah yang bertumpuk atau sangat rusak bisa tidak terdeteksi.
- Hasil berdasarkan tampilan visual dan bukan jaminan keamanan pangan. Confidence bukan ukuran akurasi.
