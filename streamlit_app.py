import os
import time
import random
import datetime
import pandas as pd
import streamlit as st

from storage import (
    init_db, get_db_connection, verify_user, log_security_event,
    CloudStorageManager
)
from mapreduce import run_agriculture_mapreduce

st.set_page_config(
    page_title="AgriCloud Monitor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database and cloud storage once per Streamlit process.
@st.cache_resource
def initialize_services():
    init_db()
    return CloudStorageManager()

cloud_storage = initialize_services()

st.markdown("""
<style>
    .stApp { background: #f4f8f5; }
    [data-testid="stSidebar"] { background: #102d26; }
    [data-testid="stSidebar"] * { color: #f0fdf4 !important; }
    .hero {
        padding: 1.4rem 1.6rem; border-radius: 16px;
        background: linear-gradient(120deg,#064e3b,#0f766e);
        color: white; margin-bottom: 1rem;
    }
    .hero h1 { color: white; margin: 0; }
    .hero p { color: #d1fae5; margin-bottom: 0; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #dce9df;
        padding: 14px; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

if "user" not in st.session_state:
    st.session_state.user = None

def query_all(sql, params=()):
    conn = get_db_connection()
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(row) for row in rows]

def current_user():
    return st.session_state.get("user")

def do_login(username, password):
    user = verify_user(username.strip(), password)
    if not user:
        log_security_event(username.strip() or "anonymous", "none", "Percobaan login gagal", "FAILED")
        return False
    st.session_state.user = {
        "id": user["id"], "username": user["username"],
        "full_name": user["full_name"], "role": user["role"]
    }
    log_security_event(user["username"], user["role"], "Login berhasil ke sistem cloud", "SUCCESS")
    return True

def require_role(*roles):
    user = current_user()
    if user and user["role"] not in roles:
        log_security_event(user["username"], user["role"], "Akses ditolak pada Streamlit", "DENIED")
        st.error("Akses ditolak: akun Anda tidak memiliki izin untuk tindakan ini.")
        return False
    return True

def load_zones():
    return query_all("SELECT * FROM farm_zones ORDER BY zone_code ASC")

def load_sensor_records():
    return query_all("SELECT * FROM sensor_logs ORDER BY recorded_at DESC")

def login_page():
    st.markdown('<div class="hero"><h1>🌱 AgriCloud Monitor</h1><p>Smart Agriculture Cloud Platform · IoT · MapReduce · Cloud Storage · RBAC</p></div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Monitoring Pertanian Cerdas Berbasis Cloud")
        st.write("Platform demonstrasi untuk memantau zona lahan, data sensor IoT, analitik MapReduce, serta penyimpanan objek pertanian.")
        st.info("Masuk menggunakan akun demo untuk mencoba fitur sesuai hak akses.")
        st.markdown("""
        **Hak akses akun demo**
        - **Admin Cloud:** seluruh fitur
        - **Ahli Agronomi:** monitoring, simulasi sensor, tambah zona, unggah file
        - **Petani / Viewer:** melihat data dan analitik
        """)
    with right:
        st.subheader("Masuk ke Dashboard")
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin / agronom / petani")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Masuk", use_container_width=True, type="primary")
        if submitted:
            if do_login(username, password):
                st.success("Login berhasil.")
                st.rerun()
            else:
                st.error("Username atau password salah.")
        with st.expander("Tampilkan akun demo"):
            st.code("Admin: admin / admin123\nAgronom: agronom / agro123\nPetani: petani / petani123")

if not current_user():
    login_page()
    st.stop()

user = current_user()
with st.sidebar:
    st.markdown("## 🌱 AgriCloud")
    st.caption("Azure Smart Farming")
    st.write(f"**{user['full_name']}**")
    st.caption(f"Role: {user['role'].upper()}")
    page = st.radio(
        "Navigasi",
        ["Monitoring Lahan", "Data Streaming IoT", "MapReduce Analytics",
         "Cloud Storage", "Cloud Architecture", "Azure & Resources"],
        label_visibility="collapsed"
    )
    st.divider()
    if st.button("Keluar (Logout)", use_container_width=True):
        log_security_event(user["username"], user["role"], "Logout dari sistem", "SUCCESS")
        st.session_state.user = None
        st.rerun()

st.markdown('<div class="hero"><h1>AgriCloud Monitor</h1><p>Sistem Monitoring Pertanian Cerdas Berbasis Cloud Computing</p></div>', unsafe_allow_html=True)

if page == "Monitoring Lahan":
    st.header("📊 Dashboard Monitoring Pertanian")
    zones = load_zones()
    logs = load_sensor_records()
    if zones:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Zona Lahan Aktif", f"{len(zones)} Zona")
        c2.metric("Rata-rata Suhu", f"{sum(x['temperature'] for x in zones)/len(zones):.1f} °C")
        c3.metric("Rata-rata Kelembaban", f"{sum(x['soil_moisture'] for x in zones)/len(zones):.1f} %")
        c4.metric("Log Telemetri", len(logs))
        st.subheader("Status Blok Lahan")
        st.dataframe(pd.DataFrame(zones)[[
            "zone_code","zone_name","commodity","area_hectare","temperature",
            "soil_moisture","soil_ph","light_lux","irrigation_status","updated_at"
        ]], use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada zona lahan.")
    can_manage = user["role"] in ("admin", "agronomist")
    if can_manage:
        with st.expander("＋ Tambah Zona Lahan"):
            with st.form("add_zone"):
                a,b = st.columns(2)
                code = a.text_input("Kode Zona", placeholder="ZN-05")
                name = b.text_input("Nama Blok Lahan")
                commodity = a.text_input("Komoditas")
                area = b.number_input("Luas (Ha)", min_value=0.1, value=1.5, step=0.1)
                save_zone = st.form_submit_button("Simpan Zona", type="primary")
            if save_zone:
                if not code.strip() or not name.strip() or not commodity.strip():
                    st.error("Semua kolom wajib diisi.")
                else:
                    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    conn = get_db_connection()
                    try:
                        conn.execute("""INSERT INTO farm_zones
                        (zone_code,zone_name,commodity,area_hectare,temperature,soil_moisture,soil_ph,light_lux,irrigation_status,updated_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (code.strip().upper(),name.strip(),commodity.strip(),area,27.5,62.0,6.3,40000,"AUTO-STANDBY",now))
                        conn.execute("""INSERT INTO sensor_logs
                        (zone_code,commodity,temperature,soil_moisture,soil_ph,light_lux,recorded_at)
                        VALUES (?,?,?,?,?,?,?)""",
                        (code.strip().upper(),commodity.strip(),27.5,62.0,6.3,40000,now))
                        conn.commit()
                        log_security_event(user["username"],user["role"],f"Menambah zona lahan {code.upper()}","SUCCESS")
                        st.success("Zona berhasil ditambahkan.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal menyimpan zona: {exc}")
                    finally:
                        conn.close()
        if st.button("⚡ Simulasi Kirim Data IoT"):
            if zones:
                zone = random.choice(zones)
                temp = round(random.uniform(22,35),1)
                moisture = round(random.uniform(35,80),1)
                ph = round(random.uniform(5.5,7.0),1)
                lux = random.randint(25000,50000)
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn = get_db_connection()
                conn.execute("""INSERT INTO sensor_logs
                (zone_code,commodity,temperature,soil_moisture,soil_ph,light_lux,recorded_at)
                VALUES (?,?,?,?,?,?,?)""",
                (zone["zone_code"],zone["commodity"],temp,moisture,ph,lux,now))
                conn.execute("""UPDATE farm_zones SET temperature=?,soil_moisture=?,soil_ph=?,light_lux=?,updated_at=? WHERE zone_code=?""",
                (temp,moisture,ph,lux,now,zone["zone_code"]))
                conn.commit(); conn.close()
                log_security_event(user["username"],user["role"],f"Simulasi ingest sensor {zone['zone_code']}","SUCCESS")
                st.success(f"Data sensor {zone['zone_code']} berhasil direkam.")
                st.rerun()
    st.subheader("Audit Keamanan & Hak Akses")
    st.dataframe(pd.DataFrame(query_all("SELECT timestamp,username,role,action,status FROM security_logs ORDER BY id DESC LIMIT 15")), use_container_width=True, hide_index=True)

elif page == "Data Streaming IoT":
    st.header("📡 Data Streaming IoT")
    st.write("Simulasi penerimaan telemetri sensor dari IoT Edge Gateway ke database cloud.")
    if user["role"] in ("admin","agronomist"):
        if st.button("▶ Terima Satu Paket Sensor", type="primary"):
            zones = load_zones()
            if zones:
                zone = random.choice(zones)
                values = (round(random.uniform(22,35),1),round(random.uniform(35,80),1),round(random.uniform(5.5,7),1),random.randint(25000,50000))
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn=get_db_connection()
                conn.execute("INSERT INTO sensor_logs (zone_code,commodity,temperature,soil_moisture,soil_ph,light_lux,recorded_at) VALUES (?,?,?,?,?,?,?)",
                             (zone["zone_code"],zone["commodity"],*values,now))
                conn.execute("UPDATE farm_zones SET temperature=?,soil_moisture=?,soil_ph=?,light_lux=?,updated_at=? WHERE zone_code=?",
                             (*values,now,zone["zone_code"]))
                conn.commit(); conn.close()
                log_security_event(user["username"],user["role"],f"Paket streaming IoT diterima: {zone['zone_code']}","SUCCESS")
                st.success("Paket sensor berhasil diterima dan disimpan.")
                st.rerun()
    else:
        st.info("Akun Petani memiliki akses baca saja.")
    records = load_sensor_records()
    st.metric("Total Paket Tersimpan",len(records))
    st.dataframe(pd.DataFrame(records),use_container_width=True,hide_index=True)

elif page == "MapReduce Analytics":
    st.header("⚙️ MapReduce Analytics")
    st.write("Pemrosesan data sensor melalui fase Map → Shuffle & Sort → Reduce.")
    records = load_sensor_records()
    if st.button("Jalankan Job MapReduce",type="primary") or "mr_result" not in st.session_state:
        st.session_state.mr_result = run_agriculture_mapreduce(records)
    result = st.session_state.mr_result
    m = result["pipeline_metrics"]
    cols=st.columns(5)
    cols[0].metric("Input Records",m["total_input_records"])
    cols[1].metric("Map Pairs",m["map_emitted_pairs"])
    cols[2].metric("Partitions",m["shuffle_partitions"])
    cols[3].metric("Reduce Groups",m["reduce_output_groups"])
    cols[4].metric("Waktu Eksekusi",f'{m["execution_time_ms"]} ms')
    with st.expander("Lihat sampel output fase MAP"):
        st.json(result["sample_map_output"])
    st.subheader("Hasil Agregasi per Komoditas")
    st.dataframe(pd.DataFrame(result["results"]),use_container_width=True,hide_index=True)

elif page == "Cloud Storage":
    st.header("☁️ Cloud Object Storage")
    info = cloud_storage.get_provider_info()
    st.write(f"**Provider:** {info['provider']}  ·  **Container:** `{info['container']}`")
    st.caption("Jika AZURE_STORAGE_CONNECTION_STRING belum diatur, aplikasi menggunakan penyimpanan lokal sementara.")
    if user["role"] in ("admin","agronomist"):
        with st.form("upload_file"):
            category=st.selectbox("Kategori File",["Foto Citra Tanaman","Laporan Panen & Tanah","Log Kalibrasi IoT"])
            uploaded=st.file_uploader("Pilih file untuk diunggah")
            upload=st.form_submit_button("☁️ Unggah ke Cloud Storage",type="primary")
        if upload:
            if uploaded is None:
                st.warning("Pilih file terlebih dahulu.")
            else:
                try:
                    saved=cloud_storage.save_file(uploaded,uploaded_by=user["username"],category=category)
                    log_security_event(user["username"],user["role"],f"Mengunggah file {uploaded.name}","SUCCESS")
                    st.success(f"File berhasil diunggah ({saved['size_kb']} KB).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Gagal mengunggah file: {exc}")
    files=cloud_storage.list_files()
    if files:
        st.dataframe(pd.DataFrame(files)[["original_name","category","size_kb","storage_uri","uploaded_by","created_at"]],use_container_width=True,hide_index=True)
        options={f"{x['original_name']} · {x['blob_name']}":x for x in files}
        selected=st.selectbox("Pilih file untuk diunduh",list(options))
        if st.button("Siapkan Unduhan"):
            item=options[selected]
            content=cloud_storage.get_file_bytes(item["blob_name"])
            if content is not None:
                st.download_button("⬇️ Download File",data=content,file_name=item["original_name"],mime="application/octet-stream")
            else:
                st.error("File tidak ditemukan pada storage.")

elif page == "Cloud Architecture":
    st.header("🏗️ Cloud Architecture")
    st.markdown("""
    **Alur sistem AgriCloud**
    1. **IoT Sensor & Edge Gateway** mengirim data suhu, kelembaban, pH, dan intensitas cahaya.
    2. **Cloud Application** menerima paket telemetri dan menyediakan autentikasi pengguna.
    3. **Cloud Database (SQLite demo)** menyimpan zona lahan, data sensor, dan audit keamanan.
    4. **MapReduce Engine** mengelompokkan data berdasarkan komoditas dan menghitung agregasi.
    5. **Cloud Object Storage** menyimpan foto, laporan, dan file kalibrasi.
    """)
    st.info("Integrasi Azure Blob Storage aktif apabila secret AZURE_STORAGE_CONNECTION_STRING telah dikonfigurasi.")

elif page == "Azure & Resources":
    st.header("🖥️ Azure & Cloud Resources")
    info=cloud_storage.get_provider_info()
    c1,c2,c3=st.columns(3)
    c1.metric("Storage Provider", "Azure Blob" if info["azure_connected"] else "Local Emulator")
    c2.metric("Azure Container",info["container"])
    c3.metric("Region",os.environ.get("AZURE_REGION","Southeast Asia"))
    st.subheader("Konfigurasi Environment")
    st.code("AZURE_STORAGE_CONNECTION_STRING=<atur melalui Streamlit Secrets>\nAZURE_STORAGE_CONTAINER=agricloud-assets\nAZURE_REGION=southeastasia\n")
    st.warning("Jangan menyimpan connection string atau password di repository GitHub.")
