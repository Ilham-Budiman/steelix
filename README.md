# Defectra AI — Steel Plate Defect Classification

Aplikasi web berbasis **Streamlit** untuk klasifikasi cacat produk pelat baja menggunakan dataset **Steel Plates Faults (UCI)** dengan perbandingan algoritma **Support Vector Machine (SVM)**, **Random Forest**, dan **Gradient Boosting**.

## Fitur Utama
- **Dataset Explorer & Preprocessing**: Upload file `faults.csv` atau gunakan generator data simulasi otomatis, lengkap dengan *StandardScaler*.
- **Model Comparison**: Evaluasi otomatis menggunakan metrik **Macro F1-Score** dan **Balanced Accuracy**.
- **Confusion Matrix (7x7)**: Visualisasi interaktif untuk 7 kelas cacat baja (*Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults*).
- **Feature Importance**: Analisis 27 fitur inspeksi fisik dan geometris pelat baja.
- **Live Defect Prediction**: Simulasi prediksi jenis cacat secara *real-time*.

## Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
