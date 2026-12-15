Steelix — Klasifikasi Cacat Produk Pelat Baja

Aplikasi analitik dan inspeksi kualitas manufaktur berbasis Streamlit dan Scikit-Learn untuk mengklasifikasikan 7 kategori cacat pelat baja (UCI / Kaggle Steel Plates Faults) secara otomatis dari 27 fitur pengukuran sensor.

Fitur Utama

Antarmuka Dark Precision: Tampilan tema gelap berlapis (Obsidian Slate) dengan kontras tinggi untuk pemantauan data inspeksi dan metrik evaluasi.

Alur Kerja Terstruktur:

Ringkasan Data: Eksplorasi distribusi 7 kelas cacat (imbalanced dataset) serta 4 kelompok utama fitur inspeksi.

Perbandingan Model: Evaluasi algoritma SVM, Random Forest, dan Gradient Boosting dengan metrik utama Macro F1-Score dan Balanced Accuracy.

Confusion Matrix & Fitur Penting: Matriks konfusi 7×7 berdampingan dengan grafik peringkat 12 fitur sensor paling berpengaruh.

Simulasi Prediksi QC: Pengujian profil cacat secara real-time beserta rekomendasi tindakan standar (SOP) lini produksi.

Kemandirian Dataset: Dilengkapi mekanisme pemuatan otomatis dataset kalibrasi internal (700 sampel) apabila file eksternal belum diunggah.

Struktur Repositori

├── app.py              # Kode utama aplikasi Streamlit Steelix
├── requirements.txt    # Daftar pustaka Python yang dibutuhkan
├── README.md           # Dokumentasi proyek
└── data/               # Direktori opsional untuk dataset faults.csv


Cara Menjalankan Secara Lokal

Instal seluruh dependensi yang diperlukan:

pip install -r requirements.txt


Jalankan aplikasi Streamlit:

streamlit run app.py
