import os
import sqlite3
import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

try:
    from azure.storage.blob import BlobServiceClient
    AZURE_SDK_AVAILABLE = True
except ImportError:
    AZURE_SDK_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "agricloud.db")
LOCAL_BUCKET_DIR = os.path.join(BASE_DIR, "cloud_storage_bucket")
os.makedirs(LOCAL_BUCKET_DIR, exist_ok=True)


class CloudStorageManager:
    """
    Abstraksi penyimpanan awan (Cloud Storage):
    - Mendukung Microsoft Azure Blob Storage secara native jika AZURE_STORAGE_CONNECTION_STRING tersedia.
    - Otomatis menggunakan Hybrid Cloud Bucket Emulator lokal jika kredensial Azure belum dipasang,
      sehingga demonstrasi unggah/unduh objek tetap berjalan 100%.
    """

    def __init__(self):
        self.conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "").strip()
        self.container_name = os.environ.get("AZURE_STORAGE_CONTAINER", "agricloud-assets")
        self.azure_enabled = False
        self.blob_service_client = None
        self.container_client = None

        if AZURE_SDK_AVAILABLE and self.conn_str:
            try:
                self.blob_service_client = BlobServiceClient.from_connection_string(self.conn_str)
                self.container_client = self.blob_service_client.get_container_client(self.container_name)
                if not self.container_client.exists():
                    self.container_client.create_container()
                self.azure_enabled = True
            except Exception as e:
                print(f"[CloudStorage] Fallback ke Hybrid Bucket Emulator: {e}")
                self.azure_enabled = False

        self._seed_sample_blob()

    def _seed_sample_blob(self):
        sample_name = "laporan_kalibrasi_sensor_2026.txt"
        sample_path = os.path.join(LOCAL_BUCKET_DIR, sample_name)
        if not os.path.exists(sample_path):
            with open(sample_path, "w", encoding="utf-8") as f:
                f.write(
                    "=== AGRICLOUD SMART AGRICULTURE - CLOUD OBJECT STORAGE ===\n"
                    "Region Azure   : Southeast Asia (Singapore)\n"
                    "Container      : agricloud-assets\n"
                    "Status Sensor  : Kalibrasi IoT NPK, Soil Moisture & DHT22 OK\n"
                    "Tanggal Audit  : 2026-12-15\n"
                )

    def get_provider_info(self):
        return {
            "provider": "Microsoft Azure Blob Storage" if self.azure_enabled else "Hybrid Cloud Storage (Azure-Compatible Bucket)",
            "azure_connected": self.azure_enabled,
            "container": self.container_name,
            "region": os.environ.get("AZURE_REGION", "southeastasia"),
            "redundancy": "LRS (Locally Redundant Storage)"
        }

    def save_file(self, file_storage, uploaded_by="admin", category="Foto Lahan"):
        filename = secure_filename(file_storage.filename)
        if not filename:
            raise ValueError("Nama file tidak valid.")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        blob_name = f"{timestamp}_{filename}"
        file_bytes = file_storage.read()
        size_kb = round(len(file_bytes) / 1024, 2)

        if self.azure_enabled and self.container_client:
            blob_client = self.container_client.get_blob_client(blob_name)
            blob_client.upload_blob(file_bytes, overwrite=True)
            storage_uri = blob_client.url
        else:
            local_path = os.path.join(LOCAL_BUCKET_DIR, blob_name)
            with open(local_path, "wb") as f:
                f.write(file_bytes)
            storage_uri = f"azure://agricloud-assets/{blob_name}"

        conn = get_db_connection()
        conn.execute(
            """
            INSERT INTO cloud_files (blob_name, original_name, category, size_kb, storage_uri, uploaded_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                blob_name,
                filename,
                category,
                size_kb,
                storage_uri,
                uploaded_by,
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
        conn.close()
        return {"blob_name": blob_name, "size_kb": size_kb, "storage_uri": storage_uri}

    def list_files(self):
        conn = get_db_connection()
        rows = conn.execute("SELECT * FROM cloud_files ORDER BY id DESC").fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_file_bytes(self, blob_name):
        safe_name = os.path.basename(blob_name)
        if self.azure_enabled and self.container_client:
            blob_client = self.container_client.get_blob_client(safe_name)
            return blob_client.download_blob().readall()
        local_path = os.path.join(LOCAL_BUCKET_DIR, safe_name)
        if os.path.exists(local_path):
            with open(local_path, "rb") as f:
                return f.read()
        return None

    def delete_file(self, blob_name):
        safe_name = os.path.basename(blob_name)
        if self.azure_enabled and self.container_client:
            try:
                self.container_client.delete_blob(safe_name)
            except Exception:
                pass
        local_path = os.path.join(LOCAL_BUCKET_DIR, safe_name)
        if os.path.exists(local_path):
            os.remove(local_path)
        conn = get_db_connection()
        conn.execute("DELETE FROM cloud_files WHERE blob_name = ?", (safe_name,))
        conn.commit()
        conn.close()


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()

    # Tabel Users (Cloud Security - RBAC)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'farmer',
            created_at TEXT NOT NULL
        )
    """)

    # Tabel Zona Lahan Pertanian (Smart Agriculture Nodes)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS farm_zones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zone_code TEXT UNIQUE NOT NULL,
            zone_name TEXT NOT NULL,
            commodity TEXT NOT NULL,
            area_hectare REAL NOT NULL,
            temperature REAL NOT NULL,
            soil_moisture REAL NOT NULL,
            soil_ph REAL NOT NULL,
            light_lux INTEGER NOT NULL,
            irrigation_status TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # Tabel Log Sensor Historis (Untuk MapReduce & Data Streaming)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sensor_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            zone_code TEXT NOT NULL,
            commodity TEXT NOT NULL,
            temperature REAL NOT NULL,
            soil_moisture REAL NOT NULL,
            soil_ph REAL NOT NULL,
            light_lux INTEGER NOT NULL,
            recorded_at TEXT NOT NULL
        )
    """)

    # Tabel Metadata Cloud Object Storage
    cur.execute("""
        CREATE TABLE IF NOT EXISTS cloud_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            blob_name TEXT UNIQUE NOT NULL,
            original_name TEXT NOT NULL,
            category TEXT NOT NULL,
            size_kb REAL NOT NULL,
            storage_uri TEXT NOT NULL,
            uploaded_by TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Tabel Audit Keamanan (Security Log)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS security_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            status TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    # Seed Users default jika kosong
    if cur.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        default_users = [
            ("admin", "Budi Santoso (Cloud & Farm Admin)", generate_password_hash("admin123"), "admin", now),
            ("agronom", "Dr. Siti Rahma (Ahli Agronomi)", generate_password_hash("agro123"), "agronomist", now),
            ("petani", "Pak Hendra (Operator Lahan)", generate_password_hash("petani123"), "farmer", now),
        ]
        cur.executemany(
            "INSERT INTO users (username, full_name, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            default_users,
        )

    # Seed Farm Zones jika kosong
    if cur.execute("SELECT COUNT(*) FROM farm_zones").fetchone()[0] == 0:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        zones = [
            ("ZN-01", "Sawah Irigasi Blok Utara", "Padi Ciherang", 2.5, 29.4, 68.5, 6.4, 42500, "AUTO-STANDBY", now),
            ("ZN-02", "Greenhouse Pintar Timur", "Cabai Rawit Merah", 0.8, 31.2, 42.0, 6.1, 38900, "IRIGASI AKTIF", now),
            ("ZN-03", "Perkebunan Dataran Tinggi", "Kopi Arabika Gayo", 4.2, 22.8, 59.3, 5.8, 31200, "AUTO-STANDBY", now),
            ("ZN-04", "Instalasi Hidroponik NFT", "Melon Golden", 0.5, 27.6, 74.2, 6.2, 46100, "NUTRISI OPTIMAL", now),
        ]
        cur.executemany(
            """
            INSERT INTO farm_zones
            (zone_code, zone_name, commodity, area_hectare, temperature, soil_moisture, soil_ph, light_lux, irrigation_status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            zones,
        )

    # Seed Sensor Logs jika kosong (24 titik data historis untuk demo MapReduce)
    if cur.execute("SELECT COUNT(*) FROM sensor_logs").fetchone()[0] == 0:
        base_time = datetime.datetime.now() - datetime.timedelta(hours=12)
        sample_logs = [
            ("ZN-01", "Padi Ciherang", 28.5, 70.1, 6.5, 41000),
            ("ZN-01", "Padi Ciherang", 29.1, 69.0, 6.4, 43200),
            ("ZN-01", "Padi Ciherang", 30.2, 66.8, 6.3, 45000),
            ("ZN-01", "Padi Ciherang", 29.4, 68.5, 6.4, 42500),
            ("ZN-02", "Cabai Rawit Merah", 30.8, 48.0, 6.2, 37500),
            ("ZN-02", "Cabai Rawit Merah", 32.1, 39.5, 6.0, 40100),
            ("ZN-02", "Cabai Rawit Merah", 31.5, 41.2, 6.1, 39400),
            ("ZN-02", "Cabai Rawit Merah", 31.2, 42.0, 6.1, 38900),
            ("ZN-03", "Kopi Arabika Gayo", 21.9, 61.0, 5.9, 29800),
            ("ZN-03", "Kopi Arabika Gayo", 23.4, 58.2, 5.7, 32500),
            ("ZN-03", "Kopi Arabika Gayo", 22.5, 60.1, 5.8, 30900),
            ("ZN-03", "Kopi Arabika Gayo", 22.8, 59.3, 5.8, 31200),
            ("ZN-04", "Melon Golden", 26.9, 75.0, 6.2, 44800),
            ("ZN-04", "Melon Golden", 28.0, 73.5, 6.3, 47200),
            ("ZN-04", "Melon Golden", 27.4, 74.8, 6.1, 45900),
            ("ZN-04", "Melon Golden", 27.6, 74.2, 6.2, 46100),
        ]
        for idx, item in enumerate(sample_logs):
            ts = (base_time + datetime.timedelta(minutes=45 * idx)).strftime("%Y-%m-%d %H:%M:%S")
            cur.execute(
                """
                INSERT INTO sensor_logs (zone_code, commodity, temperature, soil_moisture, soil_ph, light_lux, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (*item, ts),
            )

    # Seed metadata file awal
    if cur.execute("SELECT COUNT(*) FROM cloud_files").fetchone()[0] == 0:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute(
            """
            INSERT INTO cloud_files (blob_name, original_name, category, size_kb, storage_uri, uploaded_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "laporan_kalibrasi_sensor_2026.txt",
                "laporan_kalibrasi_sensor_2026.txt",
                "Log Kalibrasi IoT",
                0.32,
                "azure://agricloud-assets/laporan_kalibrasi_sensor_2026.txt",
                "admin",
                now,
            ),
        )

    conn.commit()
    conn.close()


def log_security_event(username, role, action, status="SUCCESS"):
    conn = get_db_connection()
    conn.execute(
        "INSERT INTO security_logs (username, role, action, status, timestamp) VALUES (?, ?, ?, ?, ?)",
        (username, role, action, status, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def verify_user(username, password):
    conn = get_db_connection()
    user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    if user and check_password_hash(user["password_hash"], password):
        return dict(user)
    return None
