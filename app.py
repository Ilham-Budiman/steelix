import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA VISUAL
# ==============================================================================
st.set_page_config(
    page_title="Klasifikasi Cacat Produk — Steel Plates Faults QC",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
    }
    .hero-card {
        background: linear-gradient(135deg, #131C31 0%, #1E293B 100%);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
        letter-spacing: 0.04em;
    }
    .kpi-card {
        background-color: #131C31;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    .kpi-label {
        color: #94A3B8;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0.2rem 0;
    }
    .kpi-sub {
        color: #38BDF8;
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# KONSTANTA DATASET & METADATA DOMAIN MANUFAKTUR
# ==============================================================================
FEATURE_COLS = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas",
    "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity", "Minimum_of_Luminosity",
    "Maximum_of_Luminosity", "Length_of_Conveyer", "TypeOfSteel_A300",
    "TypeOfSteel_A400", "Steel_Plate_Thickness", "Edges_Index", "Empty_Index",
    "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
    "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas"
]

TARGET_COLS = [
    "Pastry", "Z_Scratch", "K_Scatch", "Stains",
    "Dirtiness", "Bumps", "Other_Faults"
]

UCI_TRUE_COUNTS = {
    "Pastry": 158,
    "Z_Scratch": 190,
    "K_Scatch": 391,
    "Stains": 72,
    "Dirtiness": 55,
    "Bumps": 402,
    "Other_Faults": 673,
}

CLASS_COLORS = {
    "Pastry": "#F59E0B",
    "Z_Scratch": "#38BDF8",
    "K_Scatch": "#F43F5E",
    "Stains": "#A855F7",
    "Dirtiness": "#10B981",
    "Bumps": "#FB923C",
    "Other_Faults": "#64748B",
}

FAULT_SOP = {
    "Pastry": {
        "nama": "Pastry (Cacat Permukaan Rolling)",
        "penyebab": "Ketidakstabilan tekanan silinder roll atau serpihan kerak oksida tertekan ke permukaan pelat.",
        "tindakan": "Periksa tekanan roll stand terakhir, bersihkan descaler nozzle, dan lakukan inspeksi visual ulang pada batch koil.",
    },
    "Z_Scratch": {
        "nama": "Z_Scratch (Goresan Pola Zig-Zag)",
        "penyebab": "Gesekan mekanis tidak beraturan dari guide roller atau komponen pemandu jalur konveyor.",
        "tindakan": "Hentikan sementara jalur transfer, periksa kelancaran bearing guide roller, dan kalibrasi ulang alignment.",
    },
    "K_Scatch": {
        "nama": "K_Scatch (Goresan Memanjang Berarea Besar)",
        "penyebab": "Kontak keras benda tajam / gram logam pada permukaan baja tipis (umumnya tipe A400).",
        "tindakan": "Karantina pelat terdampak (REJECT / DOWNGRADE), bersihkan jalur konveyor dari serpihan logam tajam.",
    },
    "Stains": {
        "nama": "Stains (Noda Kimia / Residu Permukaan)",
        "penyebab": "Tetesan cairan pendingin (emulsi/oli) yang mengering dan meninggalkan bercak pada pelat.",
        "tindakan": "Periksa kebocoran pipa coolant dan tingkatkan tekanan air-knife pengering sebelum zona inspeksi.",
    },
    "Dirtiness": {
        "nama": "Dirtiness (Kontaminasi Kotoran Memanjang)",
        "penyebab": "Akumulasi debu industri, oli, atau partikel karbon yang menempel saat proses pemindahan.",
        "tindakan": "Aktifkan unit pembersih permukaan (brush/air blower) dan jadwalkan pembersihan sensor kamera.",
    },
    "Bumps": {
        "nama": "Bumps (Tonjolan Fisik Pelat Baja)",
        "penyebab": "Deformasi lokal akibat partikel asing terjepit di antara roll dan pelat baja.",
        "tindakan": "Inspeksi permukaan work-roll dari cacat dent/pitting dan lakukan grinding roll jika diperlukan.",
    },
    "Other_Faults": {
        "nama": "Other_Faults (Anomali Cacat Kompleks)",
        "penyebab": "Kombinasi anomali geometris atau variasi luminositas permukaan di luar 6 kategori standar.",
        "tindakan": "Tandai pelat untuk verifikasi manual oleh supervisor QC senior dan simpan citra kamera untuk pelatihan ulang.",
    },
}

FEATURE_DICTIONARY = [
    ("X_Minimum & X_Maximum", "Geometri & Koordinat", "Batas koordinat horizontal (piksel) area cacat pada bidang pelat."),
    ("Y_Minimum & Y_Maximum", "Geometri & Koordinat", "Batas koordinat vertikal (piksel) sepanjang arah pergerakan pelat."),
    ("Pixels_Areas", "Geometri & Koordinat", "Luas total piksel yang ditempati oleh anomali cacat."),
    ("X_Perimeter & Y_Perimeter", "Geometri & Koordinat", "Panjang keliling tepi cacat pada sumbu X dan sumbu Y."),
    ("Sum_of_Luminosity", "Luminositas & Optik", "Total intensitas kecerahan piksel di dalam area cacat."),
    ("Minimum & Maximum_of_Luminosity", "Luminositas & Optik", "Nilai kecerahan minimum dan maksimum pada area cacat."),
    ("Luminosity_Index", "Luminositas & Optik", "Indeks kontras kecerahan relatif terhadap latar pelat baja."),
    ("Length_of_Conveyer", "Material & Lini Produksi", "Lebar bentang konveyor tempat pelat baja melintas."),
    ("TypeOfSteel_A300 / A400", "Material & Lini Produksi", "Indikator biner jenis paduan baja (A300 vs A400)."),
    ("Steel_Plate_Thickness", "Material & Lini Produksi", "Ketebalan pelat baja dalam satuan milimeter (mm)."),
    ("Edges_Index & Empty_Index", "Indeks Bentuk & Rasio", "Rasio kedekatan cacat ke tepi pelat dan proporsi area kosong bounding-box."),
    ("Square_Index & Orientation_Index", "Indeks Bentuk & Rasio", "Tingkat kemiripan bentuk bujur sangkar dan orientasi memanjang (X vs Y)."),
    ("Outside_X_Index & Edges_X/Y_Index", "Indeks Bentuk & Rasio", "Proporsi lebar cacat terhadap lebar konveyor serta kerapatan tepi."),
    ("Outside_Global_Index", "Indeks Bentuk & Rasio", "Indikator arah dominan dimensi cacat (1 = vertikal, 0 = horizontal)."),
    ("LogOfAreas, Log_X/Y_Index, SigmoidOfAreas", "Transformasi Non-Linear", "Transformasi logaritmik dan sigmoid ukuran cacat untuk menstabilkan skala."),
]


# ==============================================================================
# GENERATOR DATASET KALIBRASI MANDIRI & PARSER CSV KAGGLE
# ==============================================================================
@st.cache_data
def generate_calibrated_dataset(n_samples: int = 700, seed: int = 42) -> pd.DataFrame:
    """Menghasilkan dataset kalibrasi terstratifikasi sesuai statistik UCI Steel Plates Faults."""
    rng = np.random.default_rng(seed)
    total_uci = sum(UCI_TRUE_COUNTS.values())

    centroids = {
        "Pastry":       {"pix": 260,  "thick": 65,  "conv": 1365, "out_x": 0.015, "edge": 0.28, "orient": 0.55,  "lum_idx": -0.08, "a400": 0.78},
        "Z_Scratch":    {"pix": 520,  "thick": 55,  "conv": 1358, "out_x": 0.024, "edge": 0.42, "orient": 0.68,  "lum_idx": -0.06, "a400": 0.25},
        "K_Scatch":     {"pix": 6800, "thick": 45,  "conv": 1680, "out_x": 0.240, "edge": 0.14, "orient": -0.45, "lum_idx": -0.17, "a400": 0.85},
        "Stains":       {"pix": 65,   "thick": 90,  "conv": 1362, "out_x": 0.008, "edge": 0.61, "orient": -0.10, "lum_idx": -0.22, "a400": 0.80},
        "Dirtiness":    {"pix": 140,  "thick": 80,  "conv": 1370, "out_x": 0.012, "edge": 0.48, "orient": 0.35,  "lum_idx": -0.14, "a400": 0.75},
        "Bumps":        {"pix": 310,  "thick": 115, "conv": 1420, "out_x": 0.019, "edge": 0.39, "orient": -0.18, "lum_idx": -0.09, "a400": 0.22},
        "Other_Faults": {"pix": 890,  "thick": 105, "conv": 1510, "out_x": 0.048, "edge": 0.31, "orient": 0.05,  "lum_idx": -0.11, "a400": 0.50},
    }

    rows = []
    for cls in TARGET_COLS:
        cnt = max(20, int(round((UCI_TRUE_COUNTS[cls] / total_uci) * n_samples)))
        c = centroids[cls]
        for _ in range(cnt):
            pixels = int(max(12, rng.normal(c["pix"], c["pix"] * 0.26)))
            thick = int(np.clip(round(rng.normal(c["thick"], 16) / 5) * 5, 40, 300))
            conv = int(np.clip(rng.normal(c["conv"], 25), 1220, 1790))
            out_x = float(np.clip(rng.normal(c["out_x"], c["out_x"] * 0.24), 0.002, 0.85))
            edge = float(np.clip(rng.normal(c["edge"], 0.13), 0.01, 0.99))
            orient = float(np.clip(rng.normal(c["orient"], 0.20), -0.99, 0.99))
            lum_idx = float(np.clip(rng.normal(c["lum_idx"], 0.08), -0.60, 0.30))
            is_a400 = 1 if rng.random() < c["a400"] else 0
            is_a300 = 1 - is_a400

            x_min = int(rng.integers(0, 1200))
            x_max = x_min + max(4, int(out_x * 1350))
            y_min = int(rng.integers(0, 4000000))
            y_max = y_min + max(4, int(pixels / max(1, (x_max - x_min))))
            sum_lum = int(max(400, pixels * rng.normal(102, 14)))

            row = {
                "X_Minimum": x_min,
                "X_Maximum": x_max,
                "Y_Minimum": y_min,
                "Y_Maximum": y_max,
                "Pixels_Areas": pixels,
                "X_Perimeter": int((x_max - x_min) * 1.4),
                "Y_Perimeter": int((y_max - y_min) * 1.4),
                "Sum_of_Luminosity": sum_lum,
                "Minimum_of_Luminosity": int(rng.integers(45, 95)),
                "Maximum_of_Luminosity": int(rng.integers(115, 160)),
                "Length_of_Conveyer": conv,
                "TypeOfSteel_A300": is_a300,
                "TypeOfSteel_A400": is_a400,
                "Steel_Plate_Thickness": thick,
                "Edges_Index": round(edge, 4),
                "Empty_Index": round(float(rng.uniform(0.15, 0.60)), 4),
                "Square_Index": round(float(rng.uniform(0.20, 0.90)), 4),
                "Outside_X_Index": round(out_x, 4),
                "Edges_X_Index": round(float(rng.uniform(0.25, 0.85)), 4),
                "Edges_Y_Index": round(float(rng.uniform(0.25, 0.85)), 4),
                "Outside_Global_Index": 1.0 if orient > 0.15 else (0.0 if orient < -0.15 else 0.5),
                "LogOfAreas": round(float(np.log10(pixels)), 4),
                "Log_X_Index": round(float(np.log10(max(2, x_max - x_min))), 4),
                "Log_Y_Index": round(float(np.log10(max(2, y_max - y_min))), 4),
                "Orientation_Index": round(orient, 4),
                "Luminosity_Index": round(lum_idx, 4),
                "SigmoidOfAreas": round(float(1.0 / (1.0 + np.exp(-pixels / 500.0))), 4),
                "Fault_Type": cls,
            }
            for t in TARGET_COLS:
                row[t] = 1 if t == cls else 0
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def parse_steel_plates_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Mendukung format Kaggle faults.csv (34 kolom one-hot) maupun format berlabel."""
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "K_Scratch" in df.columns and "K_Scatch" not in df.columns:
        df = df.rename(columns={"K_Scratch": "K_Scatch"})

    missing_features = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Kolom fitur tidak ditemukan: {missing_features[:5]} ...")

    if all(c in df.columns for c in TARGET_COLS):
        target_matrix = df[TARGET_COLS].values
        class_idx = np.argmax(target_matrix, axis=1)
        df["Fault_Type"] = [TARGET_COLS[i] for i in class_idx]
    elif "Fault_Type" in df.columns:
        df["Fault_Type"] = df["Fault_Type"].astype(str).str.strip()
        for c in TARGET_COLS:
            df[c] = (df["Fault_Type"] == c).astype(int)
    elif "target" in df.columns or "Class" in df.columns:
        col_name = "target" if "target" in df.columns else "Class"
        df["Fault_Type"] = df[col_name].astype(str).str.strip()
        for c in TARGET_COLS:
            df[c] = (df["Fault_Type"] == c).astype(int)
    else:
        raise ValueError(
            "Kolom target tidak ditemukan. Pastikan file memiliki 7 kolom one-hot "
            "(Pastry, Z_Scratch, K_Scatch, Stains, Dirtiness, Bumps, Other_Faults) "
            "atau kolom 'Fault_Type'."
        )

    clean_df = df[FEATURE_COLS + TARGET_COLS + ["Fault_Type"]].dropna().copy()
    for c in FEATURE_COLS:
        clean_df[c] = pd.to_numeric(clean_df[c], errors="coerce")
    return clean_df.dropna().reset_index(drop=True)


# ==============================================================================
# PELATIHAN & EVALUASI MODEL (SVM, RANDOM FOREST, GRADIENT BOOSTING)
# ==============================================================================
@st.cache_data
def train_and_evaluate_models(
    df: pd.DataFrame,
    test_size: float,
    svm_c: float,
    svm_kernel: str,
    rf_estimators: int,
    rf_max_depth: int,
    gb_estimators: int,
    gb_lr: float,
    gb_max_depth: int,
):
    X = df[FEATURE_COLS].copy()
    y = df["Fault_Type"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                C=svm_c,
                kernel=svm_kernel,
                class_weight="balanced",
                probability=True,
                random_state=42,
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=None if rf_max_depth == 0 else rf_max_depth,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=gb_estimators,
            learning_rate=gb_lr,
            max_depth=gb_max_depth,
            random_state=42,
        ),
    }

    results = {}
    summary_rows = []
    per_class_f1_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=TARGET_COLS)
        report = classification_report(
            y_test, y_pred, labels=TARGET_COLS, output_dict=True, zero_division=0
        )

        if name in ("Random Forest", "Gradient Boosting"):
            importances = model.feature_importances_
        else:
            scaler = model.named_steps["scaler"]
            X_scaled = scaler.transform(X_train)
            importances = np.mean(np.abs(X_scaled), axis=0)
            importances = importances / np.sum(importances)

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "balanced_accuracy": bal_acc,
            "accuracy": acc,
            "cm": cm,
            "report": report,
            "importances": importances,
        }

        summary_rows.append({
            "Algoritma": name,
            "Macro F1-Score": round(macro_f1, 4),
            "Balanced Accuracy": round(bal_acc, 4),
            "Weighted F1-Score": round(weighted_f1, 4),
            "Overall Accuracy": round(acc, 4),
            "Skor Komposit (Macro F1 + Bal Acc)/2": round((macro_f1 + bal_acc) / 2.0, 4),
        })

        for cls in TARGET_COLS:
            per_class_f1_rows.append({
                "Algoritma": name,
                "Jenis Cacat": cls,
                "F1-Score": round(report[cls]["f1-score"], 4),
                "Precision": round(report[cls]["precision"], 4),
                "Recall": round(report[cls]["recall"], 4),
                "Support": int(report[cls]["support"]),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="Skor Komposit (Macro F1 + Bal Acc)/2", ascending=False
    ).reset_index(drop=True)
    per_class_df = pd.DataFrame(per_class_f1_rows)

    return results, summary_df, per_class_df, X_train, X_test, y_train, y_test


# ==============================================================================
# SIDEBAR: DATA SOURCE & HYPERPARAMETER TUNING
# ==============================================================================
with st.sidebar:
    st.markdown("## 🏭 SteelSight QC")
    st.caption("Sistem Klasifikasi Cacat Pelat Baja • UCI / Kaggle")
    st.divider()

    st.markdown("### 1. Sumber Dataset")
    data_mode = st.radio(
        "Pilih Dataset:",
        ["Dataset Kalibrasi Bawaan (700 Sampel)", "Upload File Kaggle faults.csv"],
        index=0,
    )

    df_active = generate_calibrated_dataset(700)
    dataset_label = "Dataset Kalibrasi UCI (700 Pelat)"

    if data_mode == "Upload File Kaggle faults.csv":
        uploaded_file = st.file_uploader(
            "Unggah faults.csv (34 kolom one-hot / 28 kolom)",
            type=["csv", "txt"],
        )
        if uploaded_file is not None:
            try:
                raw_up = pd.read_csv(uploaded_file)
                df_active = parse_steel_plates_df(raw_up)
                dataset_label = f"Dataset Unggahan ({len(df_active)} Pelat)"
                st.success(f"Berhasil memuat {len(df_active)} baris & 27 fitur.")
            except Exception as exc:
                st.error(f"Format CSV tidak sesuai: {exc}")
        else:
            st.info("Unggah `faults.csv` dari Kaggle, atau gunakan dataset kalibrasi bawaan.")

    st.markdown(
        "🔗 [Dataset Asli di Kaggle (UCI Steel Plates Faults)]"
        "(https://www.kaggle.com/datasets/uciml/faulty-steel-plates)"
    )

    csv_buffer = df_active[FEATURE_COLS + TARGET_COLS].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Dataset Aktif (faults.csv)",
        data=csv_buffer,
        file_name="faults.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()
    st.markdown("### 2. Konfigurasi Pelatihan Model")
    test_size = st.slider("Rasio Data Uji (Test Split)", 0.15, 0.35, 0.20, 0.05)

    with st.expander("⚙️ Parameter SVM", expanded=False):
        svm_c = st.select_slider("Regularization (C)", options=[0.5, 1.0, 2.0, 5.0, 10.0], value=2.0)
        svm_kernel = st.selectbox("Kernel SVM", ["rbf", "poly", "linear"], index=0)

    with st.expander("🌲 Parameter Random Forest", expanded=False):
        rf_estimators = st.slider("Jumlah Trees (n_estimators)", 50, 300, 150, 25)
        rf_max_depth = st.slider("Max Depth (0 = Tanpa Batas)", 0, 25, 12, 1)

    with st.expander("🚀 Parameter Gradient Boosting", expanded=False):
        gb_estimators = st.slider("Boosting Stages", 50, 250, 120, 10)
        gb_lr = st.select_slider("Learning Rate", options=[0.03, 0.05, 0.1, 0.2], value=0.1)
        gb_max_depth = st.slider("Max Depth Tree", 2, 6, 3, 1)


# ==============================================================================
# JALANKAN PELATIHAN MODEL
# ==============================================================================
results, summary_df, per_class_df, X_train, X_test, y_train, y_test = train_and_evaluate_models(
    df_active,
    test_size,
    svm_c,
    svm_kernel,
    rf_estimators,
    rf_max_depth,
    gb_estimators,
    gb_lr,
    gb_max_depth,
)

best_algo = summary_df.iloc[0]["Algoritma"]
best_macro_f1 = summary_df.iloc[0]["Macro F1-Score"]
best_bal_acc = summary_df.iloc[0]["Balanced Accuracy"]

# ==============================================================================
# HERO BANNER & KPI RINGKASAN
# ==============================================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">MANUFACTURING QUALITY INTELLIGENCE • UCI STEEL PLATES FAULTS</div>
        <h1 style="margin:0; font-size:1.85rem; color:#F8FAFC;">
            Klasifikasi Cacat Produk Pelat Baja
        </h1>
        <p style="margin:0.45rem 0 0 0; color:#CBD5E1; font-size:0.96rem;">
            Sistem deteksi otomatis 7 kategori cacat permukaan dari 27 fitur sensor inspeksi menggunakan
            <b>SVM</b>, <b>Random Forest</b>, dan <b>Gradient Boosting</b> dengan fokus evaluasi
            <b>Macro F1-Score</b> &amp; <b>Balanced Accuracy</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
class_counts = df_active["Fault_Type"].value_counts()
imbalance_ratio = class_counts.max() / max(1, class_counts.min())

with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Sampel &amp; Fitur</div>
            <div class="kpi-value">{len(df_active):,} Pelat</div>
            <div class="kpi-sub">27 Fitur Sensor • 7 Kelas Cacat</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Model Terbaik (Komposit)</div>
            <div class="kpi-value">{best_algo}</div>
            <div class="kpi-sub">Evaluasi pada {len(X_test)} sampel uji</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Macro F1-Score Terbaik</div>
            <div class="kpi-value">{best_macro_f1:.3f}</div>
            <div class="kpi-sub">Bobot setara tiap kelas cacat</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Balanced Accuracy Terbaik</div>
            <div class="kpi-value">{best_bal_acc:.3f}</div>
            <div class="kpi-sub">Rasio Imbalance: {imbalance_ratio:.1f}x</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ==============================================================================
# TABS NAVIGASI UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Eksplorasi Dataset",
    "🤖 Komparasi Model (SVM / RF / GB)",
    "🎯 Confusion Matrix 7×7",
    "🔬 Analisis Fitur Inspeksi",
    "🔍 Simulasi Prediksi QC",
])

# ------------------------------------------------------------------------------
# TAB 1: EKSPLORASI DATASET & KETIDAKSEIMBANGAN KELAS
# ------------------------------------------------------------------------------
with tab1:
    st.subheader(f"Distribusi Kelas Cacat — {dataset_label}")
    st.info(
        "**Mengapa Macro F1 & Balanced Accuracy Penting?** Pada dataset *Steel Plates Faults*, kelas "
        "`Other_Faults` dan `Bumps` mendominasi populasi, sementara `Dirtiness` dan `Stains` jauh lebih jarang. "
        "Metrik *Macro F1* dan *Balanced Accuracy* memastikan model tidak mengabaikan cacat minoritas yang berisiko lolos ke pelanggan."
    )

    col_left, col_right = st.columns([1.35, 1])

    dist_df = (
        df_active["Fault_Type"]
        .value_counts()
        .reindex(TARGET_COLS)
        .fillna(0)
        .reset_index()
    )
    dist_df.columns = ["Jenis Cacat", "Jumlah Sampel"]

    with col_left:
        fig_bar = px.bar(
            dist_df,
            x="Jenis Cacat",
            y="Jumlah Sampel",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            text="Jumlah Sampel",
            title="Jumlah Sampel per Jenis Cacat Pelat Baja",
        )
        fig_bar.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,28,49,0.65)",
            showlegend=False,
            height=380,
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        fig_pie = px.pie(
            dist_df,
            names="Jenis Cacat",
            values="Jumlah Sampel",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            hole=0.48,
            title="Proporsi Ketidakseimbangan Kelas (%)",
        )
        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=380,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("#### Eksplorasi Distribusi Sensor per Kategori Cacat")
    selected_feat = st.selectbox(
        "Pilih Fitur Inspeksi untuk Melihat Sebaran Nilai Antar Cacat:",
        FEATURE_COLS,
        index=FEATURE_COLS.index("Pixels_Areas"),
    )

    fig_box = px.box(
        df_active,
        x="Fault_Type",
        y=selected_feat,
        color="Fault_Type",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Fault_Type": TARGET_COLS},
        title=f"Sebaran Nilai `{selected_feat}` Berdasarkan Jenis Cacat",
    )
    fig_box.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,28,49,0.65)",
        showlegend=False,
        height=380,
    )
    st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("📋 Lihat Pratinjau Dataset & Statistik Deskriptif"):
        st.dataframe(df_active.head(25), use_container_width=True)
        st.dataframe(df_active[FEATURE_COLS].describe().T.round(3), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: KOMPARASI MODEL (SVM, RANDOM FOREST, GRADIENT BOOSTING)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Evaluasi Perbandingan Algoritma Klasifikasi")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        melted_metrics = summary_df.melt(
            id_vars="Algoritma",
            value_vars=["Macro F1-Score", "Balanced Accuracy", "Overall Accuracy"],
            var_name="Metrik Evaluasi",
            value_name="Skor",
        )
        fig_metrics = px.bar(
            melted_metrics,
            x="Algoritma",
            y="Skor",
            color="Metrik Evaluasi",
            barmode="group",
            text="Skor",
            color_discrete_sequence=["#F59E0B", "#38BDF8", "#10B981"],
            title="Perbandingan Macro F1, Balanced Accuracy, dan Overall Accuracy",
        )
        fig_metrics.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,28,49,0.65)",
            yaxis_range=[0, 1.08],
            height=410,
        )
        fig_metrics.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig_metrics, use_container_width=True)

    with col_m2:
        fig_cls_f1 = px.bar(
            per_class_df,
            x="Jenis Cacat",
            y="F1-Score",
            color="Algoritma",
            barmode="group",
            color_discrete_sequence=["#A855F7", "#F59E0B", "#38BDF8"],
            title="F1-Score per Jenis Cacat (Sensitivitas Kelas Minoritas vs Mayoritas)",
        )
        fig_cls_f1.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,28,49,0.65)",
            yaxis_range=[0, 1.08],
            height=410,
        )
        st.plotly_chart(fig_cls_f1, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: CONFUSION MATRIX 7x7 & ANALISIS KESALAHAN
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Matriks Konfusi 7×7 & Laporan Klasifikasi Detail")

    col_cm_ctrl1, col_cm_ctrl2 = st.columns([1, 1])
    with col_cm_ctrl1:
        chosen_model_cm = st.selectbox(
            "Pilih Model untuk Inspeksi Confusion Matrix:",
            ["Random Forest", "Gradient Boosting", "SVM"],
            index=0,
        )
    with col_cm_ctrl2:
        cm_mode = st.radio(
            "Mode Tampilan Sel:",
            ["Persentase Baris / Recall (%)", "Jumlah Sampel (Counts)"],
            horizontal=True,
        )

    cm_raw = results[chosen_model_cm]["cm"]
    if cm_mode == "Persentase Baris / Recall (%)":
        row_sums = cm_raw.sum(axis=1, keepdims=True)
        cm_display = np.divide(cm_raw, row_sums, out=np.zeros_like(cm_raw, dtype=float), where=row_sums != 0) * 100
        text_template = "%{z:.1f}%"
        zmax = 100
        colorbar_title = "Recall (%)"
    else:
        cm_display = cm_raw
        text_template = "%{z:d}"
        zmax = None
        colorbar_title = "Jumlah"

    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm_display,
            x=TARGET_COLS,
            y=TARGET_COLS,
            colorscale="Blues",
            zmin=0,
            zmax=zmax,
            texttemplate=text_template,
            textfont={"size": 12},
            colorbar={"title": colorbar_title},
        )
    )
    fig_cm.update_layout(
        title=f"Confusion Matrix — {chosen_model_cm} (Aktual vs Prediksi)",
        xaxis_title="Kelas Prediksi Model",
        yaxis_title="Kelas Aktual Inspeksi",
        yaxis_autorange="reversed",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,28,49,0.65)",
        height=490,
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    cm_off = cm_raw.copy()
    np.fill_diagonal(cm_off, 0)
    max_err_idx = np.unravel_index(np.argmax(cm_off), cm_off.shape)
    max_err_val = cm_off[max_err_idx]
    if max_err_val > 0:
        actual_err = TARGET_COLS[max_err_idx[0]]
        pred_err = TARGET_COLS[max_err_idx[1]]
        st.warning(
            f"**Insight Diagnosis QC ({chosen_model_cm}):** Kesalahan klasifikasi paling sering terjadi saat "
            f"cacat aktual **{actual_err}** diprediksi sebagai **{pred_err}** ({max_err_val} sampel uji). "
            "Hal ini umum terjadi karena kemiripan morfologi geometris antara variasi cacat umum dan tonjolan lokal."
        )

    rep_df = per_class_df[per_class_df["Algoritma"] == chosen_model_cm].drop(columns=["Algoritma"])
    st.dataframe(rep_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 4: ANALISIS FITUR INSPEKSI
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Analisis Kontribusi Fitur Inspeksi Kualitas")

    col_fi1, col_fi2 = st.columns([1.2, 1])

    with col_fi1:
        fi_model = st.selectbox(
            "Pilih Model Basis Peringkat Fitur:",
            ["Random Forest", "Gradient Boosting", "SVM"],
            index=0,
        )
        imp_vals = results[fi_model]["importances"]
        fi_df = (
            pd.DataFrame({"Fitur Inspeksi": FEATURE_COLS, "Tingkat Kepentingan": imp_vals})
            .sort_values("Tingkat Kepentingan", ascending=False)
            .head(15)
        )
        fig_fi = px.bar(
            fi_df.iloc[::-1],
            x="Tingkat Kepentingan",
            y="Fitur Inspeksi",
            orientation="h",
            color="Tingkat Kepentingan",
            color_continuous_scale=[[0.0, "#78350F"], [0.5, "#D97706"], [1.0, "#FBBF24"]],
            title=f"Top 15 Fitur Sensor Paling Berpengaruh ({fi_model})",
        )
        fig_fi.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,28,49,0.65)",
            coloraxis_showscale=False,
            height=470,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_fi2:
        st.markdown("#### Profil Rata-Rata Fitur Utama per Kelas Cacat")
        key_feats = [
            "Pixels_Areas",
            "Steel_Plate_Thickness",
            "Outside_X_Index",
            "Orientation_Index",
            "Luminosity_Index",
            "SigmoidOfAreas",
            "Empty_Index",
        ]
        profile_df = df_active.groupby("Fault_Type")[key_feats].mean().reindex(TARGET_COLS).round(3)
        st.dataframe(profile_df, use_container_width=True)

        st.markdown("#### Kamus 27 Fitur Sensor Pelat Baja (UCI)")
        dict_df = pd.DataFrame(
            FEATURE_DICTIONARY, columns=["Kelompok Fitur", "Kategori", "Deskripsi Fisik & Optik"]
        )
        st.dataframe(dict_df, use_container_width=True, hide_index=True, height=240)

# ------------------------------------------------------------------------------
# TAB 5: SIMULASI PREDIKSI CACAT (LIVE QC INSPECTOR)
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Simulator Inspeksi Kualitas Pelat Baja (Real-Time Prediction)")
    st.write(
        "Uji parameter sensor pelat baja secara langsung menggunakan preset profil cacat atau "
        "sesuaikan nilai pengukuran inspeksi di bawah ini."
    )

    preset_choice = st.selectbox(
        "Muat Preset Profil Sensor (Opsional):",
        [
            "Custom / Nilai Median Dataset",
            "Profil K_Scatch (Goresan Luas • Pelat Tipis A400)",
            "Profil Stains (Noda Kecil • Luminositas Rendah)",
            "Profil Z_Scratch (Goresan Vertikal • Orientasi Tinggi)",
            "Profil Bumps (Tonjolan Lokal • Pelat Tebal A300)",
        ],
    )

    base_sample = df_active[FEATURE_COLS].median().to_dict()

    if "K_Scatch" in preset_choice:
        base_sample.update({
            "Pixels_Areas": 6800, "Steel_Plate_Thickness": 45, "TypeOfSteel_A300": 0,
            "TypeOfSteel_A400": 1, "Outside_X_Index": 0.24, "Orientation_Index": -0.45,
            "Luminosity_Index": -0.17, "SigmoidOfAreas": 0.99, "LogOfAreas": 3.83,
        })
    elif "Stains" in preset_choice:
        base_sample.update({
            "Pixels_Areas": 65, "Steel_Plate_Thickness": 90, "TypeOfSteel_A300": 0,
            "TypeOfSteel_A400": 1, "Outside_X_Index": 0.008, "Orientation_Index": -0.10,
            "Luminosity_Index": -0.22, "SigmoidOfAreas": 0.53, "LogOfAreas": 1.81,
            "Empty_Index": 0.22,
        })
    elif "Z_Scratch" in preset_choice:
        base_sample.update({
            "Pixels_Areas": 520, "Steel_Plate_Thickness": 55, "TypeOfSteel_A300": 1,
            "TypeOfSteel_A400": 0, "Outside_X_Index": 0.024, "Orientation_Index": 0.68,
            "Luminosity_Index": -0.06, "SigmoidOfAreas": 0.74, "LogOfAreas": 2.71,
        })
    elif "Bumps" in preset_choice:
        base_sample.update({
            "Pixels_Areas": 310, "Steel_Plate_Thickness": 115, "TypeOfSteel_A300": 1,
            "TypeOfSteel_A400": 0, "Outside_X_Index": 0.019, "Orientation_Index": -0.18,
            "Luminosity_Index": -0.09, "SigmoidOfAreas": 0.65, "LogOfAreas": 2.49,
        })

    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        in_pixels = st.number_input("Pixels_Areas (Luas Piksel)", 10, 50000, int(base_sample["Pixels_Areas"]), step=50)
        in_thick = st.slider("Steel_Plate_Thickness (mm)", 40, 300, int(base_sample["Steel_Plate_Thickness"]))
        steel_type = st.radio(
            "Jenis Paduan Baja",
            ["TypeOfSteel_A300", "TypeOfSteel_A400"],
            index=0 if base_sample["TypeOfSteel_A300"] == 1 else 1,
            horizontal=True,
        )
    with col_in2:
        in_outside_x = st.slider("Outside_X_Index", 0.001, 0.450, float(base_sample["Outside_X_Index"]), step=0.002)
        in_orient = st.slider("Orientation_Index", -0.95, 0.95, float(base_sample["Orientation_Index"]), step=0.02)
        in_empty = st.slider("Empty_Index", 0.05, 0.85, float(base_sample["Empty_Index"]), step=0.02)
    with col_in3:
        in_lum = st.slider("Luminosity_Index", -0.55, 0.25, float(base_sample["Luminosity_Index"]), step=0.01)
        in_sig = st.slider("SigmoidOfAreas", 0.10, 1.00, float(base_sample["SigmoidOfAreas"]), step=0.02)
        in_conv = st.slider("Length_of_Conveyer", 1220, 1790, int(base_sample["Length_of_Conveyer"]), step=10)

    sample_input = base_sample.copy()
    sample_input["Pixels_Areas"] = in_pixels
    sample_input["LogOfAreas"] = float(np.log10(max(1, in_pixels)))
    sample_input["Steel_Plate_Thickness"] = in_thick
    sample_input["TypeOfSteel_A300"] = 1 if steel_type == "TypeOfSteel_A300" else 0
    sample_input["TypeOfSteel_A400"] = 1 if steel_type == "TypeOfSteel_A400" else 0
    sample_input["Outside_X_Index"] = in_outside_x
    sample_input["Orientation_Index"] = in_orient
    sample_input["Empty_Index"] = in_empty
    sample_input["Luminosity_Index"] = in_lum
    sample_input["SigmoidOfAreas"] = in_sig
    sample_input["Length_of_Conveyer"] = in_conv

    input_df = pd.DataFrame([sample_input])[FEATURE_COLS]

    preds = {}
    probas = {}
    for algo_name in ["Random Forest", "Gradient Boosting", "SVM"]:
        clf = results[algo_name]["model"]
        preds[algo_name] = clf.predict(input_df)[0]
        proba_vec = clf.predict_proba(input_df)[0]
        classes_order = list(clf.classes_)
        probas[algo_name] = [proba_vec[classes_order.index(c)] for c in TARGET_COLS]

    primary_pred = preds[best_algo]
    sop_info = FAULT_SOP[primary_pred]

    st.divider()
    res_col1, res_col2 = st.columns([1.15, 1])

    with res_col1:
        st.markdown(f"### Diagnosis Utama ({best_algo}): `{sop_info['nama']}`")
        v1, v2, v3 = st.columns(3)
        v1.metric("Random Forest", preds["Random Forest"])
        v2.metric("Gradient Boosting", preds["Gradient Boosting"])
        v3.metric("SVM", preds["SVM"])

        st.markdown(
            f"""
            <div class="hero-card" style="margin-top:0.8rem;">
                <div style="color:#FBBF24; font-weight:700; margin-bottom:0.35rem;">
                    📋 Rekomendasi SOP Quality Control Lini Produksi
                </div>
                <p style="margin:0.2rem 0; color:#E2E8F0;"><b>Akar Penyebab:</b> {sop_info['penyebab']}</p>
                <p style="margin:0.4rem 0 0 0; color:#38BDF8;"><b>Tindakan Korektif:</b> {sop_info['tindakan']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_col2:
        prob_df = pd.DataFrame({
            "Jenis Cacat": TARGET_COLS,
            "Probabilitas (%)": [round(p * 100, 2) for p in probas[best_algo]],
        }).sort_values("Probabilitas (%)", ascending=True)

        fig_prob = px.bar(
            prob_df,
            x="Probabilitas (%)",
            y="Jenis Cacat",
            orientation="h",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            text="Probabilitas (%)",
            title=f"Distribusi Probabilitas 7 Kelas ({best_algo})",
        )
        fig_prob.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,28,49,0.65)",
            showlegend=False,
            xaxis_range=[0, 108],
            height=340,
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_prob, use_container_width=True)
