from pathlib import Path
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
# 1. KONFIGURASI HALAMAN & GAYA UI/UX PROFESIONAL (CLEAN LIGHT INDUSTRIAL)
# ==============================================================================
st.set_page_config(
    page_title="SteelSight QC | Klasifikasi Cacat Produk Pelat Baja",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "faults_calibration.csv"

st.markdown(
    """
    <style>
    /* Latar Utama Bersih & Cerah */
    .stApp {
        background-color: #F4F7FB;
        color: #0F172A;
    }

    /* Sidebar Bersih dengan Garis Pemisah Halus */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Hero Header Eksekutif */
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 55%, #0284C7 100%);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.14);
    }
    .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #E0F2FE;
        font-size: 0.76rem;
        font-weight: 700;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        letter-spacing: 0.05em;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-desc {
        font-size: 0.96rem;
        color: #E2E8F0;
        margin: 0.5rem 0 0 0;
        max-width: 860px;
        line-height: 1.55;
    }

    /* Kartu Alur Kerja (Workflow Guide Strip) */
    .step-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0284C7;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .step-num {
        color: #0284C7;
        font-size: 0.75rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .step-title {
        color: #0F172A;
        font-size: 0.98rem;
        font-weight: 700;
        margin: 0.15rem 0;
    }
    .step-text {
        color: #475569;
        font-size: 0.83rem;
        margin: 0;
        line-height: 1.4;
    }

    /* Kartu KPI Putih dengan Aksen Warna */
    .kpi-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.25rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .kpi-top {
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-num {
        color: #0F172A;
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }
    .kpi-foot {
        font-size: 0.82rem;
        font-weight: 600;
    }

    /* Kartu Section Putih */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }

    /* Kartu SOP Hasil Diagnosis */
    .sop-card {
        background: linear-gradient(135deg, #F0F9FF 0%, #ECFDF5 100%);
        border: 1px solid #BAE6FD;
        border-left: 5px solid #0284C7;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-top: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. METADATA DOMAIN MANUFAKTUR & DATASET UCI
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

# Palet warna cerah, kontras, dan harmonis untuk 7 kelas cacat
CLASS_COLORS = {
    "Pastry": "#D97706",       # Amber Gold
    "Z_Scratch": "#0284C7",    # Ocean Blue
    "K_Scatch": "#E11D48",     # Crimson Rose
    "Stains": "#7C3AED",       # Royal Violet
    "Dirtiness": "#059669",    # Emerald Green
    "Bumps": "#EA580C",        # Vibrant Orange
    "Other_Faults": "#475569", # Slate Gray
}

FAULT_INFO = {
    "Pastry": {
        "judul": "Pastry — Cacat Permukaan Proses Rolling",
        "ringkas": "Bercak/lipatan kecil akibat tekanan silinder roll yang tidak merata atau kerak oksida tertekan.",
        "tindakan": "Periksa tekanan roll stand akhir, bersihkan nozzle descaler, dan cek batch koil berikutnya.",
        "status": "PERLU KALIBRASI ROLL",
    },
    "Z_Scratch": {
        "judul": "Z_Scratch — Goresan Pola Zig-Zag / Diagonal",
        "ringkas": "Goresan menyudut akibat gesekan komponen pemandu (guide roller) pada jalur konveyor.",
        "tindakan": "Hentikan jalur transfer sementara, cek kelancaran bearing guide roller, dan rapikan alignment.",
        "status": "INSPEKSI MEKANIS JALUR",
    },
    "K_Scatch": {
        "judul": "K_Scatch — Goresan Memanjang Berarea Luas",
        "ringkas": "Goresan panjang dan lebar, umumnya terjadi pada pelat baja tipis tipe A400 akibat serpihan tajam.",
        "tindakan": "Karantina pelat (REJECT / DOWNGRADE) dan bersihkan jalur konveyor dari gram logam tajam.",
        "status": "KRITIS • KARANTINA PRODUK",
    },
    "Stains": {
        "judul": "Stains — Noda Kimia / Residu Cairan",
        "ringkas": "Bercak kecil dengan kontras kecerahan rendah akibat tetesan cairan pendingin (coolant/oli).",
        "tindakan": "Cek kebocoran selang coolant dan tingkatkan tekanan air-knife pengering sebelum kamera QC.",
        "status": "PERIKSA SISTEM PENDINGIN",
    },
    "Dirtiness": {
        "judul": "Dirtiness — Kontaminasi Kotoran Memanjang",
        "ringkas": "Partikel debu karbon atau residu oli yang menempel memanjang searah lintasan pelat.",
        "tindakan": "Aktifkan unit pembersih permukaan (brush/blower) dan bersihkan lensa kamera inspeksi.",
        "status": "PEMBERSIHAN LINI",
    },
    "Bumps": {
        "judul": "Bumps — Tonjolan Fisik Permukaan Pelat",
        "ringkas": "Deformasi menonjol lokal karena partikel keras terjepit di antara roll dan pelat tebal.",
        "tindakan": "Periksa permukaan work-roll dari cacat dent/pitting dan jadwalkan roll grinding.",
        "status": "PERIKSA PERMUKAAN ROLL",
    },
    "Other_Faults": {
        "judul": "Other_Faults — Anomali Cacat Kompleks",
        "ringkas": "Kombinasi anomali bentuk dan kecerahan di luar 6 kategori cacat standar pabrik.",
        "tindakan": "Tandai pelat untuk verifikasi manual oleh supervisor QC dan simpan sampel untuk evaluasi.",
        "status": "VERIFIKASI MANUAL QC",
    },
}

FEATURE_GROUPS = [
    ("Geometri & Ukuran Cacat", "Pixels_Areas, X_Perimeter, Y_Perimeter, LogOfAreas, SigmoidOfAreas",
     "Mengukur seberapa luas dan panjang area anomali pada permukaan pelat baja."),
    ("Bentuk & Orientasi", "Orientation_Index, Square_Index, Empty_Index, Outside_X_Index",
     "Membedakan apakah cacat berbentuk bulat/kotak (seperti Bumps/Stains) atau memanjang (seperti Z_Scratch/K_Scatch)."),
    ("Kecerahan Optik (Luminositas)", "Luminosity_Index, Sum_of_Luminosity, Minimum/Maximum_of_Luminosity",
     "Mengukur tingkat gelap-terangnya cacat dibandingkan permukaan baja normal di sekitarnya."),
    ("Spesifikasi Baja & Konveyor", "TypeOfSteel_A300, TypeOfSteel_A400, Steel_Plate_Thickness, Length_of_Conveyer",
     "Mencatat jenis paduan baja, ketebalan pelat (mm), dan lebar jalur konveyor saat inspeksi."),
]


# ==============================================================================
# 3. FUNGSI PEMUATAN DATASET & PELATIHAN MODEL
# ==============================================================================
def parse_steel_plates_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if "K_Scratch" in df.columns and "K_Scatch" not in df.columns:
        df = df.rename(columns={"K_Scratch": "K_Scatch"})

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom fitur berikut tidak ditemukan: {missing[:4]} ...")

    if all(c in df.columns for c in TARGET_COLS):
        idx = np.argmax(df[TARGET_COLS].values, axis=1)
        df["Fault_Type"] = [TARGET_COLS[i] for i in idx]
    elif "Fault_Type" in df.columns:
        df["Fault_Type"] = df["Fault_Type"].astype(str).str.strip()
        for c in TARGET_COLS:
            df[c] = (df["Fault_Type"] == c).astype(int)
    else:
        raise ValueError("File harus memiliki 7 kolom target one-hot atau kolom 'Fault_Type'.")

    clean_df = df[FEATURE_COLS + TARGET_COLS + ["Fault_Type"]].dropna().copy()
    for c in FEATURE_COLS:
        clean_df[c] = pd.to_numeric(clean_df[c], errors="coerce")
    return clean_df.dropna().reset_index(drop=True)


@st.cache_data
def load_default_dataset() -> pd.DataFrame:
    return parse_steel_plates_df(pd.read_csv(DEFAULT_DATA_PATH))


@st.cache_data
def train_models(
    df: pd.DataFrame,
    test_size: float,
    svm_c: float,
    rf_trees: int,
    gb_trees: int,
):
    X = df[FEATURE_COLS].copy()
    y = df["Fault_Type"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=svm_c, kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_trees, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=gb_trees, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }

    results = {}
    summary_rows = []
    per_class_rows = []

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=TARGET_COLS)
        rep = classification_report(y_test, y_pred, labels=TARGET_COLS, output_dict=True, zero_division=0)

        if name in ("Random Forest", "Gradient Boosting"):
            importances = clf.feature_importances_
        else:
            X_scaled = clf.named_steps["scaler"].transform(X_train)
            importances = np.mean(np.abs(X_scaled), axis=0)
            importances = importances / np.sum(importances)

        results[name] = {
            "model": clf,
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "accuracy": acc,
            "cm": cm,
            "importances": importances,
        }

        summary_rows.append({
            "Algoritma": name,
            "Macro F1-Score": round(macro_f1, 4),
            "Balanced Accuracy": round(bal_acc, 4),
            "Overall Accuracy": round(acc, 4),
            "Skor Rata-Rata Utama": round((macro_f1 + bal_acc) / 2.0, 4),
        })

        for cls in TARGET_COLS:
            per_class_rows.append({
                "Algoritma": name,
                "Jenis Cacat": cls,
                "F1-Score": round(rep[cls]["f1-score"], 4),
                "Precision": round(rep[cls]["precision"], 4),
                "Recall": round(rep[cls]["recall"], 4),
                "Jumlah Uji": int(rep[cls]["support"]),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by="Skor Rata-Rata Utama", ascending=False
    ).reset_index(drop=True)
    per_class_df = pd.DataFrame(per_class_rows)

    return results, summary_df, per_class_df, X_test


# ==============================================================================
# 4. SIDEBAR TERSTRUKTUR (KONTROL DATA & PARAMETER RINGKAS)
# ==============================================================================
with st.sidebar:
    st.markdown("## 🛡️ SteelSight QC")
    st.caption("Panel Kontrol Data & Model Machine Learning")
    st.divider()

    st.markdown("### 📂 1. Sumber Data Inspeksi")
    source_choice = st.radio(
        "Pilih dataset yang digunakan:",
        ["Data Kalibrasi Siap Pakai (700 Sampel)", "Unggah File Kaggle (faults.csv)"],
        index=0,
    )

    df_active = load_default_dataset()
    source_badge = "Data Kalibrasi UCI (700 Pelat)"

    if source_choice == "Unggah File Kaggle (faults.csv)":
        up_file = st.file_uploader("Pilih file faults.csv", type=["csv", "txt"])
        if up_file is not None:
            try:
                df_active = parse_steel_plates_df(pd.read_csv(up_file))
                source_badge = f"Dataset Kaggle Unggahan ({len(df_active)} Pelat)"
                st.success(f"Berhasil memuat {len(df_active):,} data pelat.")
            except Exception as err:
                st.error(f"Gagal membaca file: {err}")
        else:
            st.info("Unggah file `faults.csv` dari Kaggle, atau gunakan data siap pakai.")

    st.markdown(
        "🔗 [Download Dataset Asli di Kaggle]"
        "(https://www.kaggle.com/datasets/uciml/faulty-steel-plates)"
    )

    st.download_button(
        label="⬇️ Simpan Dataset Aktif (.csv)",
        data=df_active[FEATURE_COLS + TARGET_COLS].to_csv(index=False).encode("utf-8"),
        file_name="faults.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.divider()
    st.markdown("### ⚙️ 2. Pengaturan Model (Opsional)")
    test_ratio = st.slider("Porsi Data Uji (%)", 15, 35, 20, 5) / 100.0

    with st.expander("Sesuaikan Parameter Algoritma"):
        svm_c = st.select_slider("SVM Regularization (C)", options=[0.5, 1.0, 2.0, 5.0], value=2.0)
        rf_trees = st.slider("Random Forest (Jumlah Trees)", 50, 250, 150, 25)
        gb_trees = st.slider("Gradient Boosting (Stages)", 50, 200, 120, 10)


# ==============================================================================
# 5. EKSEKUSI PELATIHAN MODEL
# ==============================================================================
results, summary_df, per_class_df, X_test = train_models(
    df_active, test_ratio, svm_c, rf_trees, gb_trees
)

best_algo = summary_df.iloc[0]["Algoritma"]
best_f1 = summary_df.iloc[0]["Macro F1-Score"]
best_bacc = summary_df.iloc[0]["Balanced Accuracy"]

# ==============================================================================
# 6. HEADER UTAMA & PANDUAN ALUR 3 LANGKAH (AGAR MUDAH DIPAHAMI)
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-pill">MANUFACTURING QUALITY CONTROL • UCI STEEL PLATES FAULTS</div>
        <h1 class="hero-title">Sistem Klasifikasi Cacat Produk Pelat Baja</h1>
        <p class="hero-desc">
            Mendeteksi <b>7 kategori cacat permukaan baja</b> secara otomatis berdasarkan <b>27 fitur sensor inspeksi</b>
            menggunakan <b>SVM</b>, <b>Random Forest</b>, dan <b>Gradient Boosting</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Strip panduan alur penggunaan agar pengguna tidak bingung
g1, g2, g3 = st.columns(3)
with g1:
    st.markdown(
        """
        <div class="step-card">
            <div class="step-num">Langkah 1 • Data</div>
            <div class="step-title">Cek Sebaran Cacat</div>
            <p class="step-text">Lihat jumlah sampel tiap cacat pada tab pertama untuk memahami data inspeksi pabrik.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g2:
    st.markdown(
        """
        <div class="step-card" style="border-left-color: #0D9488;">
            <div class="step-num" style="color: #0D9488;">Langkah 2 • Evaluasi Model</div>
            <div class="step-title">Bandingkan Akurasi &amp; Error</div>
            <p class="step-text">Tinjau skor <b>Macro F1</b>, <b>Balanced Accuracy</b>, <b>Confusion Matrix</b>, dan fitur terpenting.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with g3:
    st.markdown(
        """
        <div class="step-card" style="border-left-color: #D97706;">
            <div class="step-num" style="color: #D97706;">Langkah 3 • Simulasi QC</div>
            <div class="step-title">Uji Prediksi Langsung</div>
            <p class="step-text">Pilih contoh profil cacat di tab terakhir untuk melihat hasil diagnosis dan saran tindakan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# 4 Kartu KPI Utama
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-top">Dataset Aktif</div>
            <div class="kpi-num">{len(df_active):,} Pelat</div>
            <div class="kpi-foot" style="color:#0284C7;">27 Fitur • 7 Kelas Cacat</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-top">Algoritma Terbaik</div>
            <div class="kpi-num">{best_algo}</div>
            <div class="kpi-foot" style="color:#0D9488;">Diuji pada {len(X_test)} sampel</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-top">Macro F1-Score</div>
            <div class="kpi-num">{best_f1:.3f}</div>
            <div class="kpi-foot" style="color:#D97706;">Adil untuk cacat minoritas</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-top">Balanced Accuracy</div>
            <div class="kpi-num">{best_bacc:.3f}</div>
            <div class="kpi-foot" style="color:#7C3AED;">Rata-rata recall 7 kelas</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ==============================================================================
# 7. NAVIGASI 4 TAB YANG RINGKAS & MUDAH DIIKUTI
# ==============================================================================
tab_data, tab_model, tab_cm_feat, tab_sim = st.tabs([
    "📊 1. Ringkasan Data",
    "🏆 2. Perbandingan Model",
    "🎯 3. Confusion Matrix & Fitur Penting",
    "🔍 4. Simulasi Prediksi QC",
])

# ------------------------------------------------------------------------------
# TAB 1: RINGKASAN DATA & KETIDAKSEIMBANGAN KELAS
# ------------------------------------------------------------------------------
with tab_data:
    st.markdown(f"### Distribusi Jenis Cacat pada {source_badge}")
    st.info(
        "**Catatan Singkat:** Jumlah data setiap cacat tidak sama (*imbalanced*). Karena itu, proyek ini memakai "
        "**Macro F1-Score** dan **Balanced Accuracy** sebagai metrik utama agar jenis cacat yang jarang (seperti `Dirtiness` dan `Stains`) tetap terdeteksi."
    )

    dist_df = (
        df_active["Fault_Type"]
        .value_counts()
        .reindex(TARGET_COLS)
        .fillna(0)
        .reset_index()
    )
    dist_df.columns = ["Jenis Cacat", "Jumlah Pelat"]
    dist_df["Proporsi (%)"] = (dist_df["Jumlah Pelat"] / len(df_active) * 100).round(1)

    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        fig_bar = px.bar(
            dist_df,
            x="Jenis Cacat",
            y="Jumlah Pelat",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            text="Jumlah Pelat",
            title="Jumlah Sampel per Kategori Cacat",
        )
        fig_bar.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            showlegend=False,
            height=370,
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        fig_donut = px.pie(
            dist_df,
            names="Jenis Cacat",
            values="Jumlah Pelat",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            hole=0.5,
            title="Persentase Tiap Jenis Cacat",
        )
        fig_donut.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            height=370,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with st.expander("📋 Lihat Tabel Contoh Data & Penjelasan Kelompok Fitur"):
        st.markdown("#### 4 Kelompok Utama Fitur Inspeksi")
        st.dataframe(
            pd.DataFrame(FEATURE_GROUPS, columns=["Kelompok", "Contoh Fitur", "Fungsi Pengukuran"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("#### 15 Baris Pertama Dataset")
        st.dataframe(df_active.head(15), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: PERBANDINGAN MODEL (SVM, RANDOM FOREST, GRADIENT BOOSTING)
# ------------------------------------------------------------------------------
with tab_model:
    st.markdown("### Perbandingan Performa Algoritma Klasifikasi")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        melted = summary_df.melt(
            id_vars="Algoritma",
            value_vars=["Macro F1-Score", "Balanced Accuracy", "Overall Accuracy"],
            var_name="Metrik",
            value_name="Nilai Skor",
        )
        fig_comp = px.bar(
            melted,
            x="Algoritma",
            y="Nilai Skor",
            color="Metrik",
            barmode="group",
            text="Nilai Skor",
            color_discrete_sequence=["#0284C7", "#0D9488", "#D97706"],
            title="Perbandingan Skor Utama Antar Algoritma",
        )
        fig_comp.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis_range=[0, 1.1],
            height=400,
        )
        fig_comp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig_comp, use_container_width=True)

    with m_col2:
        fig_f1_cls = px.bar(
            per_class_df,
            x="Jenis Cacat",
            y="F1-Score",
            color="Algoritma",
            barmode="group",
            color_discrete_sequence=["#7C3AED", "#0284C7", "#0D9488"],
            title="Ketepatan Deteksi (F1-Score) pada Setiap Jenis Cacat",
        )
        fig_f1_cls.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis_range=[0, 1.1],
            height=400,
        )
        st.plotly_chart(fig_f1_cls, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: CONFUSION MATRIX 7x7 & ANALISIS FITUR PENTING
# ------------------------------------------------------------------------------
with tab_cm_feat:
    st.markdown("### Matriks Konfusi 7×7 & Fitur Inspeksi Paling Berpengaruh")

    sel_col1, sel_col2 = st.columns([1, 1])
    with sel_col1:
        selected_model = st.selectbox(
            "Pilih Model yang Ingin Dianalisis:",
            ["Random Forest", "Gradient Boosting", "SVM"],
            index=0,
        )
    with sel_col2:
        display_mode = st.radio(
            "Tampilan Angka Confusion Matrix:",
            ["Persentase Recall (%)", "Jumlah Sampel"],
            horizontal=True,
        )

    cm_col, fi_col = st.columns([1.15, 1])

    with cm_col:
        cm_raw = results[selected_model]["cm"]
        if display_mode == "Persentase Recall (%)":
            row_sums = cm_raw.sum(axis=1, keepdims=True)
            cm_val = np.divide(cm_raw, row_sums, out=np.zeros_like(cm_raw, dtype=float), where=row_sums != 0) * 100
            txt_tpl = "%{z:.1f}%"
            z_max = 100
        else:
            cm_val = cm_raw
            txt_tpl = "%{z:d}"
            z_max = None

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_val,
                x=TARGET_COLS,
                y=TARGET_COLS,
                colorscale="Blues",
                zmin=0,
                zmax=z_max,
                texttemplate=txt_tpl,
                textfont={"size": 12},
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix — {selected_model}",
            xaxis_title="Prediksi Model",
            yaxis_title="Kondisi Aktual",
            yaxis_autorange="reversed",
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            height=450,
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with fi_col:
        imp_vals = results[selected_model]["importances"]
        fi_df = (
            pd.DataFrame({"Fitur Sensor": FEATURE_COLS, "Skor Pengaruh": imp_vals})
            .sort_values("Skor Pengaruh", ascending=False)
            .head(12)
        )
        fig_fi = px.bar(
            fi_df.iloc[::-1],
            x="Skor Pengaruh",
            y="Fitur Sensor",
            orientation="h",
            color="Skor Pengaruh",
            color_continuous_scale="Teal",
            title=f"Top 12 Fitur Sensor Terpenting ({selected_model})",
        )
        fig_fi.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            coloraxis_showscale=False,
            height=450,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("📄 Lihat Tabel Precision, Recall & F1 per Kelas"):
        st.dataframe(
            per_class_df[per_class_df["Algoritma"] == selected_model].drop(columns=["Algoritma"]),
            use_container_width=True,
            hide_index=True,
        )

# ------------------------------------------------------------------------------
# TAB 4: SIMULASI PREDIKSI QC (LIVE INSPECTOR)
# ------------------------------------------------------------------------------
with tab_sim:
    st.markdown("### Simulasi Inspeksi Kualitas Pelat Baja (Real-Time)")
    st.write("Pilih salah satu **contoh profil cacat** di bawah ini, atau ubah angka sensornya untuk melihat bagaimana model bekerja:")

    preset = st.selectbox(
        "Pilih Contoh Kasus Inspeksi:",
        [
            "Contoh 1: K_Scatch (Goresan Luas pada Pelat Tipis A400)",
            "Contoh 2: Stains (Noda Kimia Kecil dengan Kontras Gelap)",
            "Contoh 3: Z_Scratch (Goresan Vertikal/Diagonal)",
            "Contoh 4: Bumps (Tonjolan Fisik pada Pelat Tebal A300)",
            "Custom (Nilai Tengah Dataset)",
        ],
    )

    sample = df_active[FEATURE_COLS].median().to_dict()

    if "Contoh 1" in preset:
        sample.update({
            "Pixels_Areas": 16500, "Steel_Plate_Thickness": 42, "TypeOfSteel_A300": 0,
            "TypeOfSteel_A400": 1, "Outside_X_Index": 0.16, "Orientation_Index": -0.58,
            "Luminosity_Index": -0.17, "SigmoidOfAreas": 0.99, "LogOfAreas": 4.21,
        })
    elif "Contoh 2" in preset:
        sample.update({
            "Pixels_Areas": 55, "Steel_Plate_Thickness": 46, "TypeOfSteel_A300": 0,
            "TypeOfSteel_A400": 1, "Outside_X_Index": 0.004, "Orientation_Index": 0.01,
            "Luminosity_Index": -0.21, "SigmoidOfAreas": 0.15, "LogOfAreas": 1.74,
            "Empty_Index": 0.22,
        })
    elif "Contoh 3" in preset:
        sample.update({
            "Pixels_Areas": 640, "Steel_Plate_Thickness": 62, "TypeOfSteel_A300": 0,
            "TypeOfSteel_A400": 1, "Outside_X_Index": 0.017, "Orientation_Index": 0.56,
            "Luminosity_Index": -0.07, "SigmoidOfAreas": 0.60, "LogOfAreas": 2.80,
        })
    elif "Contoh 4" in preset:
        sample.update({
            "Pixels_Areas": 430, "Steel_Plate_Thickness": 98, "TypeOfSteel_A300": 1,
            "TypeOfSteel_A400": 0, "Outside_X_Index": 0.014, "Orientation_Index": -0.05,
            "Luminosity_Index": -0.09, "SigmoidOfAreas": 0.45, "LogOfAreas": 2.63,
        })

    in1, in2, in3 = st.columns(3)
    with in1:
        p_area = st.number_input("Luas Cacat (Pixels_Areas)", 10, 50000, int(sample["Pixels_Areas"]), step=50)
        p_thick = st.slider("Ketebalan Pelat (mm)", 40, 300, int(sample["Steel_Plate_Thickness"]))
    with in2:
        p_steel = st.radio(
            "Jenis Baja",
            ["TypeOfSteel_A300", "TypeOfSteel_A400"],
            index=0 if sample["TypeOfSteel_A300"] == 1 else 1,
            horizontal=True,
        )
        p_orient = st.slider("Arah Orientasi (Orientation_Index)", -0.95, 0.95, float(sample["Orientation_Index"]), step=0.02)
    with in3:
        p_out_x = st.slider("Rasio Lebar Cacat (Outside_X_Index)", 0.001, 0.450, float(sample["Outside_X_Index"]), step=0.002)
        p_lum = st.slider("Indeks Kecerahan (Luminosity_Index)", -0.55, 0.25, float(sample["Luminosity_Index"]), step=0.01)

    sample["Pixels_Areas"] = p_area
    sample["LogOfAreas"] = float(np.log10(max(1, p_area)))
    sample["Steel_Plate_Thickness"] = p_thick
    sample["TypeOfSteel_A300"] = 1 if p_steel == "TypeOfSteel_A300" else 0
    sample["TypeOfSteel_A400"] = 1 if p_steel == "TypeOfSteel_A400" else 0
    sample["Orientation_Index"] = p_orient
    sample["Outside_X_Index"] = p_out_x
    sample["Luminosity_Index"] = p_lum

    input_df = pd.DataFrame([sample])[FEATURE_COLS]

    preds = {}
    probas = {}
    for algo in ["Random Forest", "Gradient Boosting", "SVM"]:
        clf = results[algo]["model"]
        preds[algo] = clf.predict(input_df)[0]
        p_vec = clf.predict_proba(input_df)[0]
        cls_list = list(clf.classes_)
        probas[algo] = [p_vec[cls_list.index(c)] for c in TARGET_COLS]

    main_pred = preds[best_algo]
    info = FAULT_INFO[main_pred]

    st.divider()
    out_left, out_right = st.columns([1.15, 1])

    with out_left:
        st.markdown(f"#### Hasil Diagnosis Utama ({best_algo}): **{info['judul']}**")
        v1, v2, v3 = st.columns(3)
        v1.metric("Random Forest", preds["Random Forest"])
        v2.metric("Gradient Boosting", preds["Gradient Boosting"])
        v3.metric("SVM", preds["SVM"])

        st.markdown(
            f"""
            <div class="sop-card">
                <div style="font-size:0.78rem; font-weight:800; color:#0284C7; letter-spacing:0.05em;">
                    STATUS: {info['status']}
                </div>
                <p style="margin:0.4rem 0; color:#0F172A; font-size:0.92rem;">
                    <b>Karakteristik Cacat:</b> {info['ringkas']}
                </p>
                <p style="margin:0.4rem 0 0 0; color:#065F46; font-size:0.92rem;">
                    <b>Rekomendasi Tindakan QC:</b> {info['tindakan']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with out_right:
        prob_df = pd.DataFrame({
            "Jenis Cacat": TARGET_COLS,
            "Keyakinan (%)": [round(p * 100, 1) for p in probas[best_algo]],
        }).sort_values("Keyakinan (%)", ascending=True)

        fig_prob = px.bar(
            prob_df,
            x="Keyakinan (%)",
            y="Jenis Cacat",
            orientation="h",
            color="Jenis Cacat",
            color_discrete_map=CLASS_COLORS,
            text="Keyakinan (%)",
            title=f"Tingkat Keyakinan Prediksi ({best_algo})",
        )
        fig_prob.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            showlegend=False,
            xaxis_range=[0, 110],
            height=330,
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_prob, use_container_width=True)
