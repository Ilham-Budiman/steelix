# Defectra AI
**Steel Plate Defect Classification System** — aplikasi web Machine Learning untuk klasifikasi jenis cacat pada produk baja.

## Fitur aplikasi
1. Dashboard ringkasan dataset, distribusi kelas, dan performa model.
2. Dataset & Preprocessing: upload CSV, ringkasan data, distribusi target.
3. Pelatihan Model: SVM, Random Forest, dan Gradient Boosting.
4. Evaluasi Model: Macro F1, Balanced Accuracy, Accuracy, dan confusion matrix.
5. Prediksi Cacat: input fitur inspeksi dan prediksi kelas.
6. Analisis Fitur: permutation importance pada data testing.
7. Riwayat & Laporan: ringkasan eksperimen dan ekspor CSV metrik/feature importance.

## Teknologi
- Python + Flask
- Pandas + NumPy
- Scikit-learn
- Chart.js
- HTML + CSS + JavaScript

## Dataset
Gunakan **Steel Plates Faults** dari UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/198/steel+plates+faults

Ada dua cara memasukkan dataset:
- **Otomatis:** jalankan aplikasi dengan koneksi internet, buka menu Dataset & Preprocessing, lalu klik "Ambil dataset UCI otomatis".
- **Manual:** unduh file data CSV dari halaman UCI, lalu unggah melalui menu Dataset & Preprocessing.

Aplikasi menerima dua bentuk target:
- tujuh kolom indikator kelas (Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults); atau
- satu kolom target kelas seperti `Class`, `Fault`, `Target`, atau kolom terakhir.

Untuk format tujuh kolom indikator, aplikasi mengubahnya menjadi satu label kelas untuk kebutuhan klasifikasi multikelas. Jika sebuah baris memiliki lebih dari satu label aktif, implementasi ini memilih label aktif pertama dalam urutan kelas. Periksa struktur dataset sebelum digunakan dalam laporan penelitian.

## Menjalankan di komputer lokal

Disarankan Python 3.10–3.12.

### 1. Ekstrak ZIP dan buka folder proyek
```bash
cd defectra_ai_project
```

### 2. Buat virtual environment (opsional tetapi disarankan)
Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```
macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal library
```bash
pip install -r requirements.txt
```

### 4. Jalankan aplikasi
```bash
python app.py
```
Buka browser: http://127.0.0.1:5000

### 5. Alur penggunaan
1. Buka **Dataset & Preprocessing**.
2. Klik **Ambil dataset UCI otomatis** atau unggah CSV.
3. Buka **Pelatihan Model** lalu klik **Latih Semua Model**.
4. Buka **Evaluasi Model** untuk melihat metrik dan confusion matrix.
5. Buka **Analisis Fitur** untuk melihat permutation importance.
6. Buka **Prediksi Cacat** untuk mengisi nilai fitur dan menjalankan prediksi.
7. Buka **Riwayat & Laporan** untuk mengunduh ringkasan CSV.

## Deploy ke Render

1. Buat repository baru di GitHub dan upload semua isi folder proyek ini.
2. Masuk ke https://render.com dan pilih **New → Web Service**.
3. Hubungkan repository GitHub.
4. Isi konfigurasi:
   - Runtime: Python
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app`
5. Tambahkan environment variable:
   - `SECRET_KEY` = string acak yang panjang.
6. Klik Deploy.
7. Setelah deploy, buka URL Render. Muat dataset melalui menu Dataset.

**Catatan hosting:** filesystem pada paket hosting gratis tertentu bersifat sementara. Dataset yang diunggah dapat hilang saat instance restart/redeploy. Untuk demo kelas, unggah ulang CSV setelah deploy. Untuk penggunaan jangka panjang, gunakan persistent disk atau penyimpanan database/object storage.

## Deploy ke Railway
1. Buat project baru dari GitHub repository.
2. Railway akan mendeteksi Python dan `requirements.txt`.
3. Set start command: `gunicorn app:app`.
4. Tambahkan variable `SECRET_KEY`.
5. Deploy dan buka domain yang disediakan Railway.

## Catatan metodologi Machine Learning
- Pembagian data menggunakan `train_test_split(..., stratify=y)` agar proporsi kelas dijaga.
- SVM memakai `StandardScaler` dalam pipeline.
- Random Forest memakai `class_weight="balanced"`.
- Metrik utama adalah Macro F1 dan Balanced Accuracy.
- Model terbaik dipilih berdasarkan Macro F1 pada test set.
- Confusion matrix memakai urutan label kelas yang konsisten.
- Analisis fitur memakai permutation importance dengan scoring `f1_macro`.

**Penting untuk laporan:** angka performa tidak di-hardcode. Nilai akan dihitung ketika model dilatih pada dataset yang benar. Bandingkan hasil eksperimen dan dokumentasikan `random_state`, pembagian data, parameter, serta versi library. Dataset UCI mempunyai kelas yang tidak seimbang; jangan hanya melaporkan accuracy.

## Batasan versi awal
- Aplikasi ini adalah prototipe akademik, bukan sistem inspeksi industri bersertifikasi.
- Data dan model disimpan secara lokal pada folder aplikasi; deployment multi-worker atau multi-user membutuhkan penyimpanan bersama dan pengelolaan sesi yang lebih kuat.
- Prediksi membutuhkan seluruh fitur numerik yang dipakai saat training.
- Tidak ada prediksi gambar/foto; proyek ini mengklasifikasikan fitur tabular hasil inspeksi.

## Struktur folder
```text
defectra_ai_project/
├── app.py
├── requirements.txt
├── Procfile
├── render.yaml
├── README.md
├── .gitignore
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/app.js
├── data/
├── models/
└── uploads/
```
