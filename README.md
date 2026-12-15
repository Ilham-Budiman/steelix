# AgriCloud Monitor — Smart Agriculture Cloud Platform

Aplikasi web monitoring pertanian cerdas berbasis **Cloud Computing** yang dirancang untuk memenuhi seluruh ketentuan **Final Project Mata Kuliah Cloud Computing** (Tema: *Smart Agriculture*).

## 1. Pemetaan Ketentuan Tugas Project Akhir

| No | Komponen Wajib | Implementasi di AgriCloud Monitor |
|---|---|---|
| 1 | **Cloud Architecture** | Diagram arsitektur 3-layer (IoT Edge & Client → Azure Compute & Security → Azure Blob Storage & DB) tersedia di tab **Cloud Architecture** dan dokumen ini. |
| 2 | **Cloud Security** | Login terautentikasi dengan hashing password (`Werkzeug`), manajemen sesi, audit log keamanan, serta **Role-Based Access Control (RBAC)** (`admin`, `agronomist`, `farmer`). |
| 3 | **Cloud Storage** | Integrasi **Microsoft Azure Blob Storage** (`storage.py`) untuk menyimpan foto citra tanaman/laporan panen + Cloud Database untuk data sensor & zona lahan. |
| 4 | **Virtualization** | `Dockerfile` dan `docker-compose.yml` untuk menjalankan aplikasi di dalam container terisolasi pada Azure VM / Azure Container Apps. |
| 5 | **Azure Subscription** | Skrip otomatis `deploy_azure.sh` untuk provisioning Azure Resource Group, Azure Storage Account, dan Azure App Service. |
| 6 | **Resource Management** | Tab **Azure & Resources** untuk memantau CPU, RAM, kuota storage, latensi API, dan fitur simulasi **Scale Out / Scale In** instance worker. |
| 7 | **Demo Materi Tambahan** | Mengimplementasikan **2 demo sekaligus**: **Data Streaming** (Server-Sent Events IoT real-time) dan **MapReduce** (`mapreduce.py` agregasi batch komoditas). |

## 2. Akun Demo (Uji Hak Akses RBAC)

- **Admin Cloud:** `admin` / `admin123` (Akses penuh: tambah zona, kirim sensor, upload/hapus Blob Storage, scaling server)
- **Ahli Agronomi:** `agronom` / `agro123` (Bisa tambah zona, kirim sensor, jalankan MapReduce, upload file; tidak bisa scale server/hapus file)
- **Petani / Viewer:** `petani` / `petani123` (Read-only monitoring dashboard, streaming, dan laporan)

## 3. Cara Menjalankan di Lokal (Pengujian Awal)

```bash
cd agricloud-smart-agriculture
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install Flask Werkzeug python-dotenv
python app.py
```
Buka browser di: `http://127.0.0.1:5000`

## 4. Cara Deploy Online ke Microsoft Azure (Agar Dapat URL Publik)

Pastikan **Azure CLI** sudah terpasang di laptop, lalu jalankan:
```bash
chmod +x deploy_azure.sh
./deploy_azure.sh
```
Setelah selesai, Anda akan mendapatkan URL publik `https://agricloud-monitor-xxxx.azurewebsites.net` yang dapat langsung didemonstrasikan dari internet!

## Deploy ke Streamlit Community Cloud

Project ini menyediakan antarmuka Streamlit pada `streamlit_app.py`. File Flask lama (`app.py`, `templates/`, dan `static/`) tetap disertakan sebagai referensi dan tidak digunakan sebagai entry point Streamlit.

1. Ekstrak ZIP ini, lalu unggah isi folder `agricloud-smart-agriculture` ke repository GitHub.
2. Buka https://share.streamlit.io/ dan pilih repository, branch, serta file utama `streamlit_app.py`.
3. Pastikan `requirements.txt` berada di root repository yang dipilih.
4. Klik **Deploy**.
5. Jika menggunakan Azure Blob Storage, buka **App settings / Secrets** pada Streamlit Cloud lalu tambahkan:  
   `AZURE_STORAGE_CONNECTION_STRING = "connection-string-azure-anda"`  
   `AZURE_STORAGE_CONTAINER = "agricloud-assets"`  
   `AZURE_REGION = "southeastasia"`

### Akun demo
- Admin: `admin` / `admin123`
- Agronom: `agronom` / `agro123`
- Petani: `petani` / `petani123`

### Catatan hosting
Streamlit Community Cloud menggunakan filesystem aplikasi yang tidak cocok untuk penyimpanan permanen. Database SQLite dan folder storage lokal pada versi demo dapat hilang ketika aplikasi di-restart atau di-deploy ulang. Untuk data persisten, konfigurasi Azure Blob Storage dan gunakan database cloud terkelola untuk data aplikasi. Jangan commit file `.env`, password, atau Azure connection string ke GitHub.
