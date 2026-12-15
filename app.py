import os
import json
import time
import random
import datetime
import platform
from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    session,
    Response,
    send_file,
    stream_with_context,
)
import io

# Load .env secara aman (mendukung python-dotenv maupun fallback native)
def load_local_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path)
        except ImportError:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())

load_local_env()

from storage import (
    init_db,
    get_db_connection,
    verify_user,
    log_security_event,
    CloudStorageManager,
)
from mapreduce import run_agriculture_mapreduce

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "agricloud-secret-key-2026")

# Inisialisasi Database & Cloud Storage
init_db()
cloud_storage = CloudStorageManager()

# State simulasi Cloud Resource Management (Azure App Service / Container Instances)
CLOUD_CLUSTER_STATE = {
    "subscription_name": "Azure for Students / Academic Cloud Subscription",
    "resource_group": os.environ.get("AZURE_RESOURCE_GROUP", "rg-agricloud-smart-farming"),
    "region": os.environ.get("AZURE_REGION", "Southeast Asia (Singapore)"),
    "app_service_tier": "Standard S1 (Linux Container)",
    "active_instances": 2,
    "max_instances": 6,
    "min_instances": 1,
    "auto_scale_enabled": True,
    "storage_quota_mb": 5120,
    "start_time": time.time(),
}


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return jsonify({"error": "Unauthorized. Silakan login terlebih dahulu."}), 401
        return f(*args, **kwargs)
    return decorated


def roles_required(*allowed_roles):
    def wrapper(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            user = session.get("user")
            if not user:
                return jsonify({"error": "Unauthorized. Silakan login terlebih dahulu."}), 401
            if user.get("role") not in allowed_roles:
                log_security_event(
                    user.get("username", "unknown"),
                    user.get("role", "unknown"),
                    f"Akses ditolak ke {request.path}",
                    "DENIED",
                )
                return jsonify({
                    "error": f"Forbidden (RBAC): Role '{user.get('role')}' tidak memiliki izin untuk aksi ini."
                }), 403
            return f(*args, **kwargs)
        return decorated
    return wrapper


@app.route("/")
def index():
    return render_template("index.html")


# ========================
# 1. CLOUD SECURITY (AUTH & RBAC)
# ========================
@app.route("/api/auth/status", methods=["GET"])
def auth_status():
    user = session.get("user")
    return jsonify({"authenticated": bool(user), "user": user})


@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    user = verify_user(username, password)
    if not user:
        log_security_event(username or "anonymous", "none", "Percobaan login gagal", "FAILED")
        return jsonify({"error": "Username atau password salah."}), 401

    session["user"] = {
        "id": user["id"],
        "username": user["username"],
        "full_name": user["full_name"],
        "role": user["role"],
    }
    log_security_event(user["username"], user["role"], "Login berhasil ke sistem cloud", "SUCCESS")
    return jsonify({"message": "Login berhasil", "user": session["user"]})


@app.route("/api/auth/logout", methods=["POST"])
def logout():
    user = session.pop("user", None)
    if user:
        log_security_event(user["username"], user["role"], "Logout dari sistem", "SUCCESS")
    return jsonify({"message": "Logout berhasil"})


@app.route("/api/security/logs", methods=["GET"])
@login_required
def get_security_logs():
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM security_logs ORDER BY id DESC LIMIT 15").fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


# ========================
# 2. SMART AGRICULTURE MONITORING & DATA STREAMING
# ========================
@app.route("/api/zones", methods=["GET"])
@login_required
def get_zones():
    conn = get_db_connection()
    zones = conn.execute("SELECT * FROM farm_zones ORDER BY zone_code ASC").fetchall()
    conn.close()
    return jsonify([dict(z) for z in zones])


@app.route("/api/zones", methods=["POST"])
@roles_required("admin", "agronomist")
def add_zone():
    data = request.get_json(silent=True) or {}
    zone_code = data.get("zone_code", "").strip().upper()
    zone_name = data.get("zone_name", "").strip()
    commodity = data.get("commodity", "").strip()
    area_hectare = float(data.get("area_hectare", 1.0))

    if not zone_code or not zone_name or not commodity:
        return jsonify({"error": "Kode zona, nama lahan, dan komoditas wajib diisi."}), 400

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO farm_zones
            (zone_code, zone_name, commodity, area_hectare, temperature, soil_moisture, soil_ph, light_lux, irrigation_status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (zone_code, zone_name, commodity, area_hectare, 27.5, 62.0, 6.3, 40000, "AUTO-STANDBY", now),
        )
        conn.execute(
            """
            INSERT INTO sensor_logs (zone_code, commodity, temperature, soil_moisture, soil_ph, light_lux, recorded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (zone_code, commodity, 27.5, 62.0, 6.3, 40000, now),
        )
        conn.commit()
    except Exception as e:
        conn.close()
        return jsonify({"error": f"Gagal menambahkan zona: {e}"}), 400
    conn.close()

    user = session["user"]
    log_security_event(user["username"], user["role"], f"Menambah zona lahan {zone_code} ({commodity})", "SUCCESS")
    return jsonify({"message": f"Zona {zone_code} berhasil ditambahkan ke Cloud Database."})


@app.route("/api/sensors/ingest", methods=["POST"])
@roles_required("admin", "agronomist")
def ingest_sensor_data():
    """Endpoint simulasi pengiriman data dari IoT Edge Gateway ke Cloud."""
    data = request.get_json(silent=True) or {}
    zone_code = data.get("zone_code", "ZN-01")
    temp = float(data.get("temperature", round(random.uniform(23.0, 33.0), 1)))
    moisture = float(data.get("soil_moisture", round(random.uniform(38.0, 76.0), 1)))
    ph = float(data.get("soil_ph", round(random.uniform(5.7, 6.8), 2)))
    lux = int(data.get("light_lux", random.randint(30000, 48000)))

    irrigation = "IRIGASI AKTIF" if moisture < 45.0 else ("DRAINASE SIAGA" if moisture > 78.0 else "AUTO-STANDBY")
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    zone = conn.execute("SELECT * FROM farm_zones WHERE zone_code = ?", (zone_code,)).fetchone()
    if not zone:
        conn.close()
        return jsonify({"error": "Zona tidak ditemukan"}), 404

    conn.execute(
        """
        UPDATE farm_zones
        SET temperature = ?, soil_moisture = ?, soil_ph = ?, light_lux = ?, irrigation_status = ?, updated_at = ?
        WHERE zone_code = ?
        """,
        (temp, moisture, ph, lux, irrigation, now, zone_code),
    )
    conn.execute(
        """
        INSERT INTO sensor_logs (zone_code, commodity, temperature, soil_moisture, soil_ph, light_lux, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (zone_code, zone["commodity"], temp, moisture, ph, lux, now),
    )
    conn.commit()
    conn.close()

    return jsonify({
        "message": "Telemetri IoT berhasil disimpan ke Cloud DB",
        "data": {
            "zone_code": zone_code,
            "commodity": zone["commodity"],
            "temperature": temp,
            "soil_moisture": moisture,
            "soil_ph": ph,
            "light_lux": lux,
            "irrigation_status": irrigation,
            "recorded_at": now,
        },
    })


@app.route("/api/stream/telemetry")
@login_required
def stream_telemetry():
    """
    DEMO MATERI KULIAH: DATA STREAMING (Server-Sent Events / SSE)
    Mengalirkan paket telemetri sensor IoT secara real-time dari cloud ke browser.
    """
    def event_stream():
        for _ in range(30):
            conn = get_db_connection()
            zones = conn.execute("SELECT * FROM farm_zones").fetchall()
            if zones:
                target = dict(random.choice(zones))
                new_temp = round(max(18.0, min(37.0, target["temperature"] + random.uniform(-0.6, 0.7))), 1)
                new_moisture = round(max(30.0, min(85.0, target["soil_moisture"] + random.uniform(-1.5, 1.4))), 1)
                new_ph = round(max(5.2, min(7.4, target["soil_ph"] + random.uniform(-0.08, 0.08))), 2)
                new_lux = max(15000, min(55000, target["light_lux"] + random.randint(-900, 950)))
                irrigation = "IRIGASI AKTIF" if new_moisture < 45.0 else "AUTO-STANDBY"
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                conn.execute(
                    """
                    UPDATE farm_zones
                    SET temperature = ?, soil_moisture = ?, soil_ph = ?, light_lux = ?, irrigation_status = ?, updated_at = ?
                    WHERE zone_code = ?
                    """,
                    (new_temp, new_moisture, new_ph, new_lux, irrigation, now, target["zone_code"]),
                )
                conn.execute(
                    """
                    INSERT INTO sensor_logs (zone_code, commodity, temperature, soil_moisture, soil_ph, light_lux, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (target["zone_code"], target["commodity"], new_temp, new_moisture, new_ph, new_lux, now),
                )
                conn.commit()
                conn.close()

                payload = {
                    "zone_code": target["zone_code"],
                    "zone_name": target["zone_name"],
                    "commodity": target["commodity"],
                    "temperature": new_temp,
                    "soil_moisture": new_moisture,
                    "soil_ph": new_ph,
                    "light_lux": new_lux,
                    "irrigation_status": irrigation,
                    "timestamp": now,
                }
                yield f"data: {json.dumps(payload)}\n\n"
            else:
                conn.close()
            time.sleep(2.2)

    return Response(stream_with_context(event_stream()), mimetype="text/event-stream")


# ========================
# 3. DEMO MATERI KULIAH: MAPREDUCE ANALYTICS
# ========================
@app.route("/api/mapreduce/run", methods=["GET"])
@login_required
def run_mapreduce():
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM sensor_logs ORDER BY id DESC LIMIT 200").fetchall()
    conn.close()
    records = [dict(r) for r in rows]
    result = run_agriculture_mapreduce(records)
    return jsonify(result)


# ========================
# 4. CLOUD STORAGE (AZURE BLOB / OBJECT STORAGE)
# ========================
@app.route("/api/storage/info", methods=["GET"])
@login_required
def storage_info():
    return jsonify({
        "provider": cloud_storage.get_provider_info(),
        "files": cloud_storage.list_files(),
    })


@app.route("/api/storage/upload", methods=["POST"])
@roles_required("admin", "agronomist")
def storage_upload():
    if "file" not in request.files:
        return jsonify({"error": "File tidak ditemukan dalam request."}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Pilih file terlebih dahulu."}), 400
    category = request.form.get("category", "Foto Kondisi Lahan")
    user = session["user"]
    try:
        meta = cloud_storage.save_file(f, uploaded_by=user["username"], category=category)
        log_security_event(user["username"], user["role"], f"Upload objek ke Cloud Storage: {meta['blob_name']}", "SUCCESS")
        return jsonify({"message": "File berhasil disimpan ke Cloud Storage!", "file": meta})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/storage/download/<path:blob_name>", methods=["GET"])
@login_required
def storage_download(blob_name):
    data = cloud_storage.get_file_bytes(blob_name)
    if data is None:
        return jsonify({"error": "File tidak ditemukan di Cloud Storage."}), 404
    return send_file(
        io.BytesIO(data),
        as_attachment=True,
        download_name=os.path.basename(blob_name),
    )


@app.route("/api/storage/delete/<path:blob_name>", methods=["DELETE"])
@roles_required("admin")
def storage_delete(blob_name):
    cloud_storage.delete_file(blob_name)
    user = session["user"]
    log_security_event(user["username"], user["role"], f"Hapus objek dari Cloud Storage: {blob_name}", "SUCCESS")
    return jsonify({"message": "Objek berhasil dihapus dari Cloud Storage."})


# ========================
# 5. CLOUD RESOURCE MANAGEMENT & AZURE STATUS
# ========================
@app.route("/api/resources", methods=["GET"])
@login_required
def get_resources():
    conn = get_db_connection()
    log_count = conn.execute("SELECT COUNT(*) FROM sensor_logs").fetchone()[0]
    file_usage_kb = conn.execute("SELECT COALESCE(SUM(size_kb), 0) FROM cloud_files").fetchone()[0]
    conn.close()

    uptime_sec = int(time.time() - CLOUD_CLUSTER_STATE["start_time"])
    instances = CLOUD_CLUSTER_STATE["active_instances"]
    # Simulasi beban CPU & RAM proporsional terhadap jumlah instance (auto-scaling effect)
    base_cpu = 46.0 / max(1, instances)
    cpu_percent = round(min(92.0, base_cpu + random.uniform(3.5, 11.2)), 1)
    ram_percent = round(min(88.0, (54.0 / max(1, instances)) + random.uniform(4.0, 9.5)), 1)

    return jsonify({
        "azure": {
            "subscription": CLOUD_CLUSTER_STATE["subscription_name"],
            "resource_group": CLOUD_CLUSTER_STATE["resource_group"],
            "region": CLOUD_CLUSTER_STATE["region"],
            "app_service_tier": CLOUD_CLUSTER_STATE["app_service_tier"],
            "storage_provider": cloud_storage.get_provider_info()["provider"],
            "azure_blob_live": cloud_storage.azure_enabled,
            "runtime": f"Python {platform.python_version()} ({platform.system()})",
        },
        "metrics": {
            "cpu_usage_percent": cpu_percent,
            "ram_usage_percent": ram_percent,
            "active_instances": instances,
            "min_instances": CLOUD_CLUSTER_STATE["min_instances"],
            "max_instances": CLOUD_CLUSTER_STATE["max_instances"],
            "auto_scale_enabled": CLOUD_CLUSTER_STATE["auto_scale_enabled"],
            "storage_used_mb": round(file_usage_kb / 1024 + 12.4, 2),
            "storage_quota_mb": CLOUD_CLUSTER_STATE["storage_quota_mb"],
            "total_telemetry_records": log_count,
            "uptime_seconds": uptime_sec,
            "api_latency_ms": random.randint(18, 42),
        },
    })


@app.route("/api/resources/scale", methods=["POST"])
@roles_required("admin")
def scale_resources():
    data = request.get_json(silent=True) or {}
    action = data.get("action", "up")
    curr = CLOUD_CLUSTER_STATE["active_instances"]
    if action == "up" and curr < CLOUD_CLUSTER_STATE["max_instances"]:
        CLOUD_CLUSTER_STATE["active_instances"] = curr + 1
    elif action == "down" and curr > CLOUD_CLUSTER_STATE["min_instances"]:
        CLOUD_CLUSTER_STATE["active_instances"] = curr - 1

    user = session["user"]
    log_security_event(
        user["username"],
        user["role"],
        f"Scaling Cloud Instance ({action.upper()}) -> {CLOUD_CLUSTER_STATE['active_instances']} node aktif",
        "SUCCESS",
    )
    return jsonify({
        "message": f"Cluster berhasil di-scale menjadi {CLOUD_CLUSTER_STATE['active_instances']} instance aktif.",
        "active_instances": CLOUD_CLUSTER_STATE["active_instances"],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
