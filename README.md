# FreshScan AI

**Klasifikasi Kesegaran Buah Berbasis Citra Digital Menggunakan CNN dan EfficientNetB0 dengan Grad-CAM**

Proyek UAP Machine Learning — kategori Agriculture, Image Data. Aplikasi mengklasifikasikan penampilan visual apel, pisang dan jeruk menjadi enam kelas. Bukan alat pengujian keamanan pangan. Hasil tidak berlaku untuk buah atau objek yang tidak termasuk kelas pelatihan.

## 1. Dataset

- Sumber: [Fruits fresh and rotten for classification — Sriram Reddy Kalluri, Kaggle](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- Dataset dilaporkan berisi 13.599 gambar (10.901 train dan 2.698 test). Jumlah yang benar-benar dipakai akan muncul setelah audit, bukan angka yang dihardcode.
- Kelas: `freshapples`, `freshbanana`, `freshoranges`, `rottenapples`, `rottenbanana`, `rottenoranges`.
- Unduh dari Kaggle, ekstrak ke `data/`. Program mencari folder `train/` dan `test/` secara otomatis, termasuk bila berada di subfolder `dataset/`.

```text
data/
└── dataset/              # nama folder pembungkus bebas
    ├── train/
    │   ├── freshapples/
    │   ├── freshbanana/
    │   ├── freshoranges/
    │   ├── rottenapples/
    │   ├── rottenbanana/
    │   └── rottenoranges/
    └── test/             # enam subfolder kelas yang sama
```

Jangan memasukkan arsip dataset mentah atau token Kaggle ke repository publik. Periksa lisensi dan ketentuan sumber sebelum mendistribusikan dataset atau bobot terlatih.

## 2. Struktur proyek

```text
FreshScanAI/
├── app.py                     # Flask + REST API
├── train.py                   # training kedua model dan evaluasi
├── freshscan/
│   ├── config.py              # label dan lokasi artefak
│   ├── data.py                # audit, split, preprocessing
│   ├── models.py              # Custom CNN + EfficientNetB0
│   ├── evaluation.py          # metrik dan grafik
│   └── inference.py           # prediksi dan Grad-CAM
├── templates/                 # halaman HTML/Jinja
├── static/                    # CSS dan JavaScript
├── artifacts/                 # output training (awal kosong)
├── data/                      # dataset (awal kosong)
├── tests/                     # unit test
├── FreshScan_Colab.ipynb       # notebook training
├── pyproject.toml             # PDM
├── requirements.txt           # alternatif pip
├── Dockerfile                 # deployment Docker
└── README.md
```

## 3. Persiapan di Windows (VS Code)

Gunakan **Python 3.11** (proyek mendukung 3.10–3.12), buka folder `FreshScanAI` sebagai workspace VS Code, lalu buka terminal PowerShell di folder tersebut.

### Pilihan A — PDM (sesuai modul)

```powershell
py -3.11 -m pip install --user pdm
pdm use 3.11
pdm install
pdm run python -c "import tensorflow as tf; print(tf.__version__)"
```

Jika `pdm` tidak ditemukan pada PATH, buka terminal baru atau gunakan `py -3.11 -m pdm` sebagai pengganti perintah `pdm`.

### Pilihan B — pip dan virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika memilih pip, ganti `pdm run python` pada perintah berikut dengan `.\.venv\Scripts\python.exe`.

## 4. Training

Rekomendasi: training di Google Colab dengan GPU, karena TensorFlow modern pada Windows native umumnya menggunakan CPU. Buka notebook `FreshScan_Colab.ipynb` untuk langkah training dan ekspor hasil. Training juga bisa langsung di terminal lokal:

```powershell
pdm run python train.py --data data --epochs 15 --batch 32 --size 224
```

Jika RAM/GPU tidak cukup, kecilkan batch ke 16 atau 8. Training EfficientNet mengunduh bobot ImageNet saat pertama kali dipakai. Jangan pakai `--no-pretrained` untuk eksperimen final; opsi itu hanya untuk pengujian offline. Jika hendak menambah variasi selama training, tersedia `--augment` untuk flip horizontal dan rotasi ringan pada train saja. Default tanpa augmentasi agar dataset yang dilaporkan cukup besar tanpa memperbanyak berkas. Bila menggunakan augmentasi online, jelaskan mekanismenya ke asisten dan konfirmasi cara penerapan batas 1:4 dari modul; jumlah gambar fisik tidak bertambah.

Pipeline:

1. Audit semua file, cek gambar invalid, dan hilangkan duplikat piksel identik. Test bawaan diberi prioritas; gambar identik pada train dibuang. Jika piksel identik memiliki label berbeda, audit menghentikan training agar konflik ditinjau.
2. Ambil validation set 20% dari train yang lolos audit menggunakan stratified split. Test bawaan tetap dipisahkan dari pemilihan model. Split manifest disimpan dan kedua model memakai split yang sama.
3. Resize RGB 224×224. Custom CNN memiliki rescaling 1/255 internal. EfficientNetB0 menerima piksel 0–255 karena sudah memiliki preprocessing internal.
4. Latih Custom CNN dari awal dan EfficientNetB0 dengan backbone ImageNet yang dibekukan serta classifier head baru. Keduanya menggunakan Adam, sparse categorical crossentropy dari logits, early stopping, dan pengurangan learning rate saat validation loss stagnan.
5. Simpan checkpoint terbaik berdasarkan validation loss, lalu evaluasi pada test set sekali per model. Accuracy, macro precision, macro recall, macro F1, classification report, confusion matrix, dan kurva training dihasilkan dari eksperimen nyata.

**Catatan validitas:** deduplikasi ini hanya mendeteksi piksel identik, bukan foto serupa yang dirotasi, dicrop, atau diubah pencahayaannya. Dataset dapat mengandung variasi dari foto sumber yang sama. Tinjau kemiripan train/test dan, bila informasi sumber tersedia, gunakan pemisahan berdasarkan kelompok foto sumber untuk evaluasi yang lebih ketat. Jangan menganggap jumlah gambar unik pasti mencapai target 5.000 sebelum audit. Jika hasil audit di bawah batas minimum, cari tambahan data yang sah sebelum eksperimen final.

Output `artifacts/`:

- `cnn.keras`, `efficientnet.keras`: bobot dan arsitektur model terlatih.
- `metadata.json`: ukuran input dan urutan kelas yang digunakan aplikasi.
- `comparison.json`, `*_metrics.json`, `*_history.json`: hasil evaluasi.
- `*_confusion.png`, `*_curves.png`: grafik asli.
- `dataset_audit.json`, `split_manifest.csv`: distribusi data dan catatan audit (manifest berisi path lokal, jangan dipublikasikan tanpa menyunting).

Jika training di Colab, unduh ZIP hasil dari notebook lalu ekstrak **isi** folder artifacts ke `FreshScanAI/artifacts/` di laptop.

## 5. Menjalankan website

```powershell
pdm run python app.py
```

Buka http://127.0.0.1:5000/ pada browser. Website dapat dibuka sebelum training, tetapi prediksi dinonaktifkan hingga kedua model dan metadata tersedia. Jika model belum tersedia, API mengembalikan HTTP 503. Halaman `/evaluation` menampilkan metrik yang benar-benar tersimpan. `/health` menyediakan status kesiapan model.

Fitur: unggah dan drag-and-drop foto, input kamera perangkat yang mendukung atribut capture, probabilitas enam kelas, hasil kedua model, indikator perbedaan prediksi, Grad-CAM kedua model, tabel evaluasi, confusion matrix dan learning curves. Foto diproses di memori dan tidak disimpan oleh kode aplikasi. Grad-CAM menggunakan gradient logit kelas prediksi terhadap feature map konvolusional; warna hangat menunjukkan kontribusi positif relatif, bukan lokasi kerusakan yang tersegmentasi. Confidence merupakan softmax, bukan probabilitas keamanan pangan. Ambang 65% hanya heuristik tampilan, tidak dikalibrasi.

## 6. Pengujian

```powershell
pdm run python -m pip install pytest
pdm run python -m pytest -q tests
```

Atau `pdm add -dG test pytest` lalu `pdm run pytest -q tests`. Test data menggunakan gambar sintetis hanya untuk memeriksa split dan duplikasi; tidak dipakai untuk hasil UAP. Test model memakai bobot acak untuk mengecek shape, satu batch training, dan gradien; tidak membuktikan akurasi dataset nyata. Tambahkan uji beberapa foto baru dari kamera yang tidak ada dalam dataset, termasuk kasus salah prediksi, dan dokumentasikan hasil sendiri.

## 7. Deployment publik

Opsi: deploy Docker ke layanan yang mendukung container Python dan model TensorFlow, misalnya Hugging Face Spaces (Docker SDK). Pilihan hosting bergantung pada kuota akun, persetujuan usia yang berlaku, dan sumber daya layanan. Jangan membuka akses dari laptop pribadi melalui port forwarding.

1. Pastikan kedua model, metadata, grafik, dan metrik ada di `artifacts/`. Hapus `split_manifest.csv` dan bagian `rejected` dari `dataset_audit.json` sebelum publikasi jika memuat path pribadi. Jangan unggah dataset mentah.
2. Buat repository Space dengan SDK Docker melalui antarmuka layanan, jika memenuhi syarat penggunaan akun. Salin isi proyek dan artefak model yang sudah dilatih. File `.keras` sengaja diabaikan oleh `.gitignore` untuk repo pengembangan; bila perlu unggah secara eksplisit ke repo deployment, sesuai batas ukuran dan aturan Git LFS penyedia. Dockerfile menjalankan Waitress pada port 7860.
3. Untuk Hugging Face Spaces, tambahkan metadata YAML berikut **di awal README pada repo Space**:

```yaml
---
title: FreshScan AI
sdk: docker
app_port: 7860
---
```

4. Tunggu build pada layanan, buka halaman aplikasi, periksa `/health` bernilai `models_ready: true`, lalu uji satu gambar. Catat URL live demo sebenarnya. Jangan menulis link demo sebelum berhasil deploy.

Uji Docker lokal opsional jika Docker tersedia:

```bash
docker build -t freshscan-ai .
docker run --rm -p 127.0.0.1:7860:7860 freshscan-ai
```

Buka `http://127.0.0.1:7860/`. Container publik memiliki pembatasan upload 8 MB; hosting publik masih memerlukan pengawasan penggunaan sumber daya dan pembatasan permintaan bila menerima lalu lintas besar.

## 8. Repository GitHub dan pengumpulan

Buat repository sendiri (misalnya `freshscan-ai`). Dari terminal di folder proyek:

```bash
git init
git add .
git commit -m "Initial FreshScan AI project"
git branch -M main
git remote add origin https://github.com/USERNAME/freshscan-ai.git
git push -u origin main
```

Ganti `USERNAME` dengan akun sendiri. Periksa `git status` sebelum commit agar dataset, token, file model besar, serta path pribadi tidak ikut terunggah. Jika model tidak ikut repository, dokumentasikan cara training atau lokasi unduh bobot yang sah. Isi bagian hasil dan demo setelah eksperimen selesai:

- Link repository: **belum dibuat**.
- Link live demo: **belum tersedia**.
- Hasil perbandingan: **belum dilatih**. Lihat `/evaluation` atau `artifacts/comparison.json` sesudah training.
- Analisis pribadi: jelaskan perbedaan arsitektur, alasan memilih validation loss, kelas yang sering tertukar, keterbatasan data, dan hasil uji foto baru.

## 9. Referensi teknis

- [Kaggle dataset](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
- [Keras EfficientNet](https://keras.io/api/applications/efficientnet/efficientnet_models/)
- [Keras Grad-CAM example](https://keras.io/examples/vision/grad_cam/)
- [Flask deployment](https://flask.palletsprojects.com/en/stable/deploying/)

Kode ini merupakan rancangan proyek pembelajaran yang perlu dipahami, diuji, dan disesuaikan dengan hasil eksperimen kamu sendiri serta aturan orisinalitas UAP. Tidak ada akurasi atau bobot hasil training yang dibuat-buat.
