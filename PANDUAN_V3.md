# FreshScan AI V3.1 — Multi-Fruit + Validasi Objek

Upgrade ini khusus proyek FreshScan AI V2 yang sudah berjalan. Tidak memerlukan training ulang. Model YOLO11n COCO hanya mendeteksi lokasi dan jenis buah; dua classifier asli (`cnn.keras`, `efficientnet.keras`) menentukan kondisi visual setiap crop. Dalam mode Multi-Fruit, keduanya harus sepakat dengan jenis detektor serta melewati threshold untuk memberi status segar/busuk. Jika kedua classifier tidak mengonfirmasi jenis buah, objek diabaikan. Jika jenis cocok tetapi kondisi berbeda atau confidence rendah, statusnya **Perlu tinjau**. Mode satu buah memakai detektor yang sama, menolak gambar tanpa buah yang didukung atau dengan beberapa buah. Auto-scan tetap berjalan ketika tidak ada deteksi. Pada mode satu buah, ambang YOLO 50%; hasil classifier confidence rendah diberi peringatan. Detektor pretrained tidak menjamin semua objek asing ditolak; uji pada mangga, semangka, benda, dan frame kosong.

## A. Backup dan instalasi

1. Hentikan Flask dengan `Ctrl+C`.
2. Backup `app.py`, `templates/base.html`, `templates/index.html`, dan `static/app.js` (di luar proyek). Jika `app.py` sudah dimodifikasi sendiri, simpan backup dan gabungkan perubahan dengan versi ini; validasi endpoint prediksi juga berubah.
3. Ekstrak ZIP ke root `FreshScanAI` (lokasi `app.py`). Replace file yang sudah ada dalam ZIP; termasuk `app.py`, `templates/base.html`, `templates/index.html`, dan `static/app.js`. File V3 lainnya juga diperbarui jika sudah terpasang. Jangan mengganti `pyproject.toml`, `pdm.lock`, `.venv`, `artifacts`, atau `static/style.css`.
4. Di terminal PowerShell VS Code, jalankan:

```powershell
$env:PDM_REQUEST_TIMEOUT = "180"
$env:PDM_INSTALL_PARALLEL = "false"
pdm add "ultralytics>=8.3,<9"
```

PDM akan menambahkan Ultralytics dan dependensinya (PyTorch, OpenCV, dll.). PyTorch dapat membutuhkan unduhan yang besar. Jangan menghapus lockfile atau virtualenv jika timeout; coba `pdm install` kembali. Jika ada konflik resolver, simpan log. Pertahankan TensorFlow 2.18.1 dan Keras 3.15.1 yang sudah berhasil digunakan. Jangan menjalankan training ulang.

5. Unduh bobot resmi pretrained ke root proyek, sekali saja. Jalankan dari root `FreshScanAI`:

```powershell
pdm run python -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); print('YOLO siap')"
```

File `yolo11n.pt` harus muncul di sebelah `app.py`. Jangan menggunakan checkpoint dari sumber tidak tepercaya. Bobot tidak disertakan dalam ZIP patch.

6. Uji import dan classifier lama:

```powershell
pdm run python -c "import tensorflow as tf, keras, ultralytics; print(tf.__version__, keras.__version__, ultralytics.__version__)"
pdm run python -m unittest discover -s tests -p test_multi.py
pdm run python app.py
```

Buka `http://127.0.0.1:5000/multi` di Edge. Untuk prediksi satu buah, buka menu Prediksi lama. Halaman evaluasi dan seluruh file hasil training tidak diubah.

## B. Pemakaian

- Upload foto beberapa apel, pisang dan jeruk, atau aktifkan kamera pada halaman Multi-Fruit.
- Klik Deteksi & klasifikasi buah atau Ambil foto & deteksi. Gunakan auto-scan untuk memindai berulang; jeda 1,5 detik dihitung setelah respons selesai. Model berjalan CPU secara default.
- Kotak hijau = segar, merah = busuk, kuning = perlu tinjau. Ambang deteksi YOLO default 50%, kesepakatan classifier default 65%; angka ini heuristik, bukan hasil kalibrasi. Ubah slider untuk eksperimen.
- Klik objek atau tombol Lihat Grad-CAM. Sistem berhenti auto-scan dan melakukan inferensi ulang atas crop yang dipilih memakai endpoint /api/multi/explain yang memvalidasi kembali kotak pada gambar asli. Unduh heatmap jika perlu.
- Unduh gambar beranotasi PNG atau Cetak / PDF (pilih Save as PDF pada dialog cetak browser).
- Jika Simpan ringkasan dicentang, hasil scan manual masuk SQLite. Riwayat tidak menyimpan gambar. Maksimum 200 scan per browser, 10.000 scan total di server. Cookie mengisolasi riwayat per browser, bukan sistem login. Auto-scan tidak disimpan secara otomatis. Ekspor CSV berisi detail tiap buah. Hapus riwayat hanya untuk browser saat ini. Penyimpanan deployment bisa bersifat sementara jika host tidak menyediakan volume persisten.

## C. Batasan dan uji UAP

- Maksimum 16 deteksi per frame; browser resize gambar hingga 1280 piksel. YOLO pretrained dapat melewatkan buah busuk, objek kecil, atau objek bertumpuk. Bukan tracking objek lintas frame; hitungan bukan jumlah unik kumulatif. Kotak melekat pada snapshot hasil, bukan video yang sedang bergerak.
- Confidence deteksi dan klasifikasi bukan akurasi eksperimen, dan kesegaran visual tidak menjamin keamanan pangan.
- Test foto 1 buah, 3 jenis buah, dua buah jenis sama, campuran segar/busuk, buah bertumpuk, tanpa buah, kamera ditolak, dan upload invalid. Catat prediksi nyata. Uji Grad-CAM kedua model, reload riwayat, hapus, CSV, PNG, cetak PDF, dan halaman evaluasi lama.
- Tes pembaruan V3.1: sintaks Python/JS dan unit test sintetis validasi/crop/status/tanpa deteksi. Kamera dan model asli belum diuji untuk patch ini. TensorFlow, Ultralytics dan Flask tidak tersedia untuk pengujian end-to-end pada lingkungan pembuat patch; model asli, SQLite route dan webcam fisik harus diverifikasi di laptop.

## D. GitHub dan deployment (setelah lolos tes lokal)

File runtime SQLite otomatis dibuat di `instance/freshscan_v3.sqlite3`. Tambahkan ke `.gitignore` tanpa menghapus aturan lama:

```gitignore
instance/
*.sqlite3
*.sqlite3-journal
*.pt
*.zip
```

Jangan unggah dataset asli, file ZIP, atau `.venv` ke GitHub. Perbarui README dengan model YOLO sebagai pendukung, hasil eksperimen aktual, dan keterbatasan. Perbarui requirements deployment sesuai versi yang telah berhasil diuji, termasuk Keras dan Ultralytics. Dockerfile versi lama belum disesuaikan untuk YOLO/PyTorch; host harus menyediakan bobot YOLO dan kedua model classifier, library OS yang dibutuhkan OpenCV, RAM cukup serta HTTPS untuk kamera. Belum ada deployment publik yang dilakukan.

YOLO11n / Ultralytics: https://docs.ultralytics.com/models/yolo11/ — cek ketentuan AGPL-3.0/Enterprise sebelum distribusi atau deployment publik. Patuhi lisensi kode dan bobot, serta ketentuan dataset Kaggle. Jangan mengklaim mAP YOLO pada dataset buah tanpa evaluasi berlabel bounding box.
