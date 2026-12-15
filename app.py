import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ==========================================
# KONFIGURASI HALAMAN & STYLING
# ==========================================
st.set_page_config(
    page_title="Defectra AI — Steel Plate Defect Classification",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
}

.eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #6366f1;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}

.page-title {
    font-size: 1.85rem;
    font-weight: 800;
    color: #0f172a;
    margin: 0;
    line-height: 1.2;
}

.page-sub {
    color: #64748b;
    font-size: 0.95rem;
    margin-top: 0.3rem;
    margin-bottom: 1.25rem;
}

.stat-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.stat-card.highlight {
    background: linear-gradient(135deg, #eef2ff 0%, #f5f3ff 100%);
    border-color: #c7d2fe;
}

.stat-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #64748b;
    margin-bottom: 0.35rem;
}

.stat-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.2;
}

.stat-card.highlight .stat-value {
    color: #4338ca;
}

.stat-foot {
    font-size: 0.78rem;
    color: #64748b;
    margin-top: 0.35rem;
}

.info-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #6366f1;
    border-radius: 10px;
    padding: 0.85rem 1rem;
    font-size: 0.88rem;
    color: #334155;
    margin-top: 0.75rem;
}

.step-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem;
    height: 100%;
}

.step-badge {
    display: inline-block;
    background: #eef2ff;
    color: #4f46e5;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    margin-bottom: 0.45rem;
}

.brand-box {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.4rem 0 1rem 0;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 1rem;
}

.brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    font-weight: 800;
    font-size: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: center;
}

.status-pill {
    background: #f1f5f9;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    font-size: 0.82rem;
    margin-top: 1rem;
}

.footer-note {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid #e2e8f0;
    color: #64748b;
    font-size: 0.8rem;
    display: flex;
    justify-content: space-between;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================
# KONSTANTA & INISIALISASI STATE
# ==========================================
UCI_COLUMNS = [
    "X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas",
    "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity", "Minimum_of_Luminosity",
    "Maximum_of_Luminosity", "Length_of_Conveyer", "TypeOfSteel_A300",
    "TypeOfSteel_A400", "Steel_Plate_Thickness", "Edges_Index", "Empty_Index",
    "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
    "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index",
    "Orientation_Index", "Luminosity_Index", "SigmoidOfAreas",
    "Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"
]

UCI_FAULT_TARGETS = [
    "Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"
]

DEFAULT_STATE = {
    "loaded": False,
    "X": None,
    "y": None,
    "raw_df": None,
    "rows": 0,
    "features": 0,
    "classes": 0,
    "feature_names": [],
    "class_names": [],
    "class_counts": {},
    "source": "",
    "models": {},
    "metrics": {},
    "best_model": None,
    "confusion": None,
    "importance": None,
    "test_size": 0.2,
    "prediction_result": None,
    "prefill_values": {},
}

for key, val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ==========================================
# FUNGSI HELPER DATASET & MODEL
# ==========================================
def parse_and_store_dataset(df: pd.DataFrame, source_label: str):
    """Memproses dataframe Steel Plates Faults (format one-hot UCI maupun target tunggal)."""
    df = df.dropna(how="all").copy()
    if df.shape[1] < 2:
        raise ValueError("Dataset harus memiliki minimal 1 kolom fitur dan 1 kolom target.")

    # Cek apakah dataset memiliki 7 kolom target one-hot standar UCI
    if all(col in df.columns for col in UCI_FAULT_TARGETS):
        target_df = df[UCI_FAULT_TARGETS].apply(pd.to_numeric, errors="coerce").fillna(0)
        y = target_df.idxmax(axis=1)
        X = df.drop(columns=UCI_FAULT_TARGETS)
    else:
        # Cek apakah 7 kolom terakhir berupa indikator biner (0/1)
        last_7 = df.iloc[:, -7:].apply(pd.to_numeric, errors="coerce")
        is_onehot = (
            df.shape[1] >= 10
            and not last_7.isna().any().any()
            and set(np.unique(last_7.values)).issubset({0, 1})
            and (last_7.sum(axis=1) == 1).all()
        )
        if is_onehot:
            y = last_7.idxmax(axis=1)
            X = df.iloc[:, :-7]
        else:
            # Gunakan kolom terakhir sebagai target multikelas
            y = df.iloc[:, -1].astype(str)
            X = df.iloc[:, :-1]

    # Konversi seluruh fitur menjadi numerik
    X = X.apply(pd.to_numeric, errors="coerce")
    valid_cols = [c for c in X.columns if not X[c].isna().all()]
    X = X[valid_cols]

    if X.shape[1] == 0:
        raise ValueError("Tidak ditemukan fitur numerik yang valid pada dataset.")

    class_counts = y.value_counts().to_dict()
    class_names = sorted(list(class_counts.keys()))

    # Simpan ke session_state dan reset hasil eksperimen lama
    st.session_state.update({
        "loaded": True,
        "X": X,
        "y": y,
        "raw_df": df,
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "classes": int(len(class_names)),
        "feature_names": list(X.columns),
        "class_names": class_names,
        "class_counts": class_counts,
        "source": source_label,
        "models": {},
        "metrics": {},
        "best_model": None,
        "confusion": None,
        "importance": None,
        "prediction_result": None,
        "prefill_values": X.median(numeric_only=True).to_dict(),
    })


@st.cache_data(show_spinner=False)
def fetch_uci_steel_plates() -> pd.DataFrame:
    """Mengunduh dataset Steel Plates Faults dari UCI Machine Learning Repository."""
    urls = [
        ("https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA", "tab"),
        ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/steel-plates-fault.csv", "csv"),
    ]
    last_err = None
    for url, fmt in urls:
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            if fmt == "tab":
                df = pd.read_csv(io.StringIO(resp.text), sep=r"\s+", header=None)
                if df.shape[1] == len(UCI_COLUMNS):
                    df.columns = UCI_COLUMNS
                return df
            else:
                return pd.read_csv(io.StringIO(resp.text))
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Gagal mengambil dataset dari UCI Repository: {last_err}")


def train_all_models(test_size: float = 0.2):
    """Melatih SVM, Random Forest, dan Gradient Boosting pada split stratified yang sama."""
    X = st.session_state["X"]
    y = st.session_state["y"]
    class_names = st.session_state["class_names"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    pipelines = {
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", SVC(probability=True, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
    }

    trained_models = {}
    metrics_dict = {}
    confusions = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        trained_models[name] = pipe
        metrics_dict[name] = {
            "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
        }
        confusions[name] = confusion_matrix(y_test, y_pred, labels=class_names)

    best_model = max(metrics_dict.items(), key=lambda item: item[1]["macro_f1"])[0]

    # Hitung Permutation Importance untuk model terbaik
    perm = permutation_importance(
        trained_models[best_model],
        X_test,
        y_test,
        n_repeats=8,
        random_state=42,
        scoring="f1_macro",
        n_jobs=-1,
    )
    importance_df = (
        pd.DataFrame({
            "feature": X.columns,
            "importance": perm.importances_mean,
            "std": perm.importances_std,
        })
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )

    st.session_state.update({
        "models": trained_models,
        "metrics": metrics_dict,
        "best_model": best_model,
        "confusion": confusions,
        "importance": importance_df,
        "test_size": test_size,
        "prediction_result": None,
    })


def render_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <h1 class="page-title">{title}</h1>
        <p class="page-sub">{subtitle}</p>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label: str, value: str, foot: str, highlight: bool = False):
    cls = "stat-card highlight" if highlight else "stat-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# SIDEBAR NAVIGASI
# ==========================================
PAGES = {
    "Dashboard": "▦  Dashboard",
    "Dataset & Preprocessing": "▤  Dataset & Preprocessing",
    "Pelatihan Model": "◈  Pelatihan Model",
    "Evaluasi Model": "▥  Evaluasi Model",
    "Prediksi Cacat": "⌕  Prediksi Cacat",
    "Analisis Fitur": "⌁  Analisis Fitur",
    "Riwayat & Laporan": "▧  Riwayat & Laporan",
}

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-icon">D</div>
            <div>
                <div style="font-weight:800;font-size:1.05rem;color:#0f172a;">Defectra AI</div>
                <div style="font-size:0.68rem;font-weight:700;color:#64748b;letter-spacing:0.06em;">
                    STEEL PLATE CLASSIFICATION
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("WORKSPACE")
    selected_label = st.radio(
        "Navigasi Workspace",
        options=list(PAGES.values()),
        index=list(PAGES.keys()).index(st.session_state["nav_page"]),
        label_visibility="collapsed",
    )
    # Sinkronkan pilihan radio dengan state halaman
    for k, v in PAGES.items():
        if v == selected_label:
            st.session_state["nav_page"] = k
            break

    status_color = "#10b981" if st.session_state["loaded"] else "#f59e0b"
    status_text = "Dataset siap digunakan" if st.session_state["loaded"] else "Menunggu dataset"
    st.markdown(
        f"""
        <div class="status-pill">
            <div style="font-weight:700;color:#0f172a;">
                <span style="color:{status_color};">●</span> ML Workspace
            </div>
            <div style="color:#64748b;font-size:0.78rem;margin-top:2px;">{status_text}</div>
        </div>
        <div style="margin-top:0.85rem;padding:0.6rem 0.85rem;border-radius:10px;background:#ffffff;border:1px solid #e2e8f0;display:flex;align-items:center;gap:0.65rem;">
            <div style="width:32px;height:32px;border-radius:50%;background:#e0e7ff;color:#4338ca;font-weight:700;font-size:0.8rem;display:flex;align-items:center;justify-content:center;">DS</div>
            <div>
                <div style="font-weight:700;font-size:0.84rem;color:#0f172a;">Data Scientist</div>
                <div style="font-size:0.74rem;color:#64748b;">Administrator</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

page = st.session_state["nav_page"]

# ==========================================
# HALAMAN 1: DASHBOARD
# ==========================================
if page == "Dashboard":
    col_head, col_btn = st.columns([4, 1])
    with col_head:
        render_header(
            "OVERVIEW / MACHINE LEARNING",
            "Selamat datang di Defectra AI ✦",
            "Platform klasifikasi cacat produk baja berbasis Machine Learning.",
        )
    with col_btn:
        st.write("")
        if st.button("＋ Kelola Dataset", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Dataset & Preprocessing"
            st.rerun()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        rows_fmt = f"{st.session_state['rows']:,}".replace(",", ".") if st.session_state["loaded"] else "—"
        render_stat_card("Total Data ▤", rows_fmt, "Baris data inspeksi")
    with c2:
        feat_fmt = str(st.session_state["features"]) if st.session_state["loaded"] else "—"
        render_stat_card("Jumlah Fitur ⌗", feat_fmt, "Fitur hasil inspeksi")
    with c3:
        cls_fmt = str(st.session_state["classes"]) if st.session_state["loaded"] else "—"
        render_stat_card("Kelas Cacat ◉", cls_fmt, "Kategori target klasifikasi")
    with c4:
        best = st.session_state["best_model"]
        best_f1 = (
            f"Macro F1: {st.session_state['metrics'][best]['macro_f1']:.3f}"
            if best
            else "Macro F1: —"
        )
        render_stat_card("Model Terbaik ✧", best or "Belum ada", best_f1, highlight=True)

    st.write("")
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.subheader("Distribusi Kelas Cacat")
            st.caption("Jumlah data pada setiap kategori")
            if st.session_state["loaded"]:
                df_dist = pd.DataFrame({
                    "Kelas Cacat": list(st.session_state["class_counts"].keys()),
                    "Jumlah": list(st.session_state["class_counts"].values()),
                })
                fig_dist = px.bar(
                    df_dist,
                    x="Kelas Cacat",
                    y="Jumlah",
                    color="Kelas Cacat",
                    text="Jumlah",
                    color_discrete_sequence=px.colors.qualitative.Safe,
                )
                fig_dist.update_layout(
                    showlegend=False,
                    height=310,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="",
                    yaxis_title="Jumlah Sampel",
                )
                st.plotly_chart(fig_dist, use_container_width=True)
            else:
                st.info("Dataset belum dimuat. Unggah CSV atau ambil dataset UCI untuk melihat distribusi kelas.")

    with right:
        with st.container(border=True):
            st.subheader("Perbandingan Performa Model")
            st.caption("Macro F1 pada data testing")
            if st.session_state["metrics"]:
                df_m = pd.DataFrame([
                    {"Model": k, "Macro F1": v["macro_f1"]}
                    for k, v in st.session_state["metrics"].items()
                ])
                fig_m = px.bar(
                    df_m,
                    x="Model",
                    y="Macro F1",
                    text=df_m["Macro F1"].map(lambda x: f"{x:.4f}"),
                    color="Model",
                    color_discrete_sequence=["#6366f1", "#10b981", "#8b5cf6"],
                )
                fig_m.update_layout(
                    showlegend=False,
                    height=310,
                    yaxis_range=[0, 1.05],
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="",
                )
                st.plotly_chart(fig_m, use_container_width=True)
            else:
                st.info("Belum ada hasil training. Latih model pada menu Pelatihan Model untuk membandingkan performa.")

    with st.container(border=True):
        st.subheader("Informasi Dataset")
        st.caption("Ringkasan sumber dan struktur data")
        i1, i2, i3, i4, i5 = st.columns(5)
        i1.markdown(f"**Sumber**<br>{st.session_state['source'] or 'UCI Machine Learning Repository'}", unsafe_allow_html=True)
        i2.markdown("**Nama Dataset**<br>Steel Plates Faults", unsafe_allow_html=True)
        i3.markdown("**Tipe Masalah**<br>Klasifikasi multikelas", unsafe_allow_html=True)
        i4.markdown("**Missing Values**<br>Ditangani dengan median imputation", unsafe_allow_html=True)
        i5.markdown("**Target**<br>Jenis cacat produk", unsafe_allow_html=True)

# ==========================================
# HALAMAN 2: DATASET & PREPROCESSING
# ==========================================
elif page == "Dataset & Preprocessing":
    render_header(
        "DATA MANAGEMENT",
        "Dataset & Preprocessing",
        "Masukkan dataset inspeksi baja dan siapkan data sebelum pelatihan model.",
    )

    col_up, col_info = st.columns(2)

    with col_up:
        with st.container(border=True):
            st.subheader("Upload Dataset")
            st.caption("Unggah file CSV Steel Plates Faults (Maksimal 25 MB)")
            uploaded_file = st.file_uploader(
                "Pilih file CSV", type=["csv"], label_visibility="collapsed"
            )
            if uploaded_file is not None:
                if st.button("Upload Dataset", type="primary", use_container_width=True):
                    try:
                        df_csv = pd.read_csv(uploaded_file)
                        parse_and_store_dataset(df_csv, f"File CSV ({uploaded_file.name})")
                        st.success(f"Dataset '{uploaded_file.name}' berhasil dimuat!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Gagal memproses file CSV: {e}")

            st.divider()
            if st.button("↓ Ambil dataset UCI otomatis", use_container_width=True):
                with st.spinner("Mengunduh dataset Steel Plates Faults dari UCI Repository..."):
                    try:
                        df_uci = fetch_uci_steel_plates()
                        parse_and_store_dataset(df_uci, "UCI Machine Learning Repository")
                        st.success("Dataset UCI Steel Plates Faults berhasil dimuat!")
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

    with col_info:
        with st.container(border=True):
            st.subheader("Informasi Dataset")
            st.caption("Ringkasan dataset aktif")
            f1, f2 = st.columns(2)
            f1.metric("Total Data", st.session_state["rows"] if st.session_state["loaded"] else "—")
            f2.metric("Jumlah Fitur", st.session_state["features"] if st.session_state["loaded"] else "—")
            f3, f4 = st.columns(2)
            f3.metric("Kelas Cacat", st.session_state["classes"] if st.session_state["loaded"] else "—")
            f4.metric("Sumber", st.session_state["source"] if st.session_state["loaded"] else "Belum dimuat")

            st.markdown(
                """
                <div class="info-box">
                    <b>Preprocessing otomatis:</b> konversi fitur numerik, imputasi median untuk nilai kosong, dan stratified train-test split.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.subheader("Alur Preprocessing")
        st.caption("Langkah persiapan data yang diterapkan saat training")
        s1, s2, s3, s4 = st.columns(4)
        steps = [
            ("01", "Validasi data", "Periksa fitur dan target"),
            ("02", "Imputasi", "Median untuk missing value"),
            ("03", "Scaling", "StandardScaler khusus SVM"),
            ("04", "Split data", "Stratified train-test split"),
        ]
        for col, (num, title_s, desc_s) in zip([s1, s2, s3, s4], steps):
            col.markdown(
                f"""
                <div class="step-card">
                    <span class="step-badge">{num}</span>
                    <div style="font-weight:700;color:#0f172a;">{title_s}</div>
                    <div style="font-size:0.82rem;color:#64748b;margin-top:2px;">{desc_s}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state["loaded"]:
        with st.container(border=True):
            st.subheader("Distribusi Target")
            st.caption("Jumlah baris per kelas")
            total = st.session_state["rows"]
            for cls_name, cnt in st.session_state["class_counts"].items():
                pct = cnt / total
                c_lbl, c_bar, c_val = st.columns([2, 6, 1])
                c_lbl.write(f"**{cls_name}**")
                c_bar.progress(min(max(pct, 0.0), 1.0))
                c_val.write(f"**{cnt}** ({pct*100:.1f}%)")

        with st.expander("Pratinjau 10 Baris Pertama Dataset"):
            st.dataframe(st.session_state["raw_df"].head(10), use_container_width=True)

# ==========================================
# HALAMAN 3: PELATIHAN MODEL
# ==========================================
elif page == "Pelatihan Model":
    render_header(
        "MODEL EXPERIMENTS",
        "Pelatihan Model",
        "Latih dan bandingkan tiga algoritma klasifikasi pada dataset yang sama.",
    )

    m1, m2, m3 = st.columns(3)
    algos = [
        ("◈", "SVM", "Support Vector Machine"),
        ("▥", "Random Forest", "Ensemble Decision Trees"),
        ("↗", "Gradient Boosting", "Sequential Boosting"),
    ]
    for col, (ico, title_a, desc_a) in zip([m1, m2, m3], algos):
        with col:
            with st.container(border=True):
                st.markdown(f"### {ico} {title_a}")
                st.caption(desc_a)
                st.markdown("`Multiclass`")

    with st.container(border=True):
        st.subheader("Konfigurasi Eksperimen")
        st.caption("Pengaturan pembagian data untuk seluruh model")

        c_ts, c_rs, c_st, c_act = st.columns([2, 1.5, 1.5, 2])
        with c_ts:
            test_size_map = {
                "20% — rekomendasi": 0.2,
                "25%": 0.25,
                "30%": 0.3,
                "10%": 0.1,
            }
            selected_ts_label = st.selectbox("Test size", list(test_size_map.keys()), index=0)
            chosen_test_size = test_size_map[selected_ts_label]
        with c_rs:
            st.text_input("Random state", value="42", disabled=True)
        with c_st:
            st.text_input("Strategi split", value="Stratified", disabled=True)
        with c_act:
            st.write("")
            st.write("")
            train_clicked = st.button("▶ Latih Semua Model", type="primary", use_container_width=True)

        if train_clicked:
            if not st.session_state["loaded"]:
                st.warning("Muat dataset terlebih dahulu di halaman Dataset & Preprocessing.")
            else:
                with st.spinner("Melatih SVM, Random Forest, dan Gradient Boosting..."):
                    train_all_models(test_size=chosen_test_size)
                st.success(f"Pelatihan selesai! Model terbaik: {st.session_state['best_model']}")
                st.rerun()

        st.markdown(
            """
            <div class="info-box">
                SVM menggunakan <b>StandardScaler</b>. Random Forest menggunakan <b>class_weight balanced</b>. Seluruh model dievaluasi pada test set yang sama.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("Hasil Perbandingan Model")
        st.caption("Nilai dihitung setelah training berhasil")
        if st.session_state["metrics"]:
            rows_tbl = []
            for name, m in st.session_state["metrics"].items():
                rows_tbl.append({
                    "MODEL": name,
                    "MACRO F1": round(m["macro_f1"], 4),
                    "BALANCED ACCURACY": round(m["balanced_accuracy"], 4),
                    "ACCURACY": round(m["accuracy"], 4),
                    "STATUS": "★ Model terbaik" if name == st.session_state["best_model"] else "Selesai",
                })
            st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada hasil pelatihan. Muat dataset terlebih dahulu, lalu klik Latih Semua Model.")

# ==========================================
# HALAMAN 4: EVALUASI MODEL
# ==========================================
elif page == "Evaluasi Model":
    render_header(
        "MODEL PERFORMANCE",
        "Evaluasi Model",
        "Evaluasi model menggunakan metrik yang sesuai untuk distribusi kelas tidak seimbang.",
    )

    if not st.session_state["metrics"]:
        st.info("Evaluasi belum tersedia. Jalankan pelatihan model terlebih dahulu.")
    else:
        best = st.session_state["best_model"]
        best_m = st.session_state["metrics"][best]

        e1, e2, e3 = st.columns(3)
        with e1:
            render_stat_card("Model Terbaik", best, "Berdasarkan Macro F1", highlight=True)
        with e2:
            render_stat_card("Macro F1", f"{best_m['macro_f1']:.4f}", "Rata-rata F1 antar kelas")
        with e3:
            render_stat_card("Balanced Accuracy", f"{best_m['balanced_accuracy']:.4f}", "Rata-rata recall per kelas")

        st.write("")
        left_eval, right_eval = st.columns(2)

        with left_eval:
            with st.container(border=True):
                selected_cm_model = st.selectbox(
                    "Pilih Model untuk Confusion Matrix",
                    options=list(st.session_state["metrics"].keys()),
                    index=list(st.session_state["metrics"].keys()).index(best),
                )
                st.caption("Baris = aktual · Kolom = prediksi")
                cm = st.session_state["confusion"][selected_cm_model]
                labels = st.session_state["class_names"]

                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                )
                fig_cm.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_cm, use_container_width=True)

        with right_eval:
            with st.container(border=True):
                st.subheader("Perbandingan Metrik")
                st.caption("Macro F1 dan Balanced Accuracy")
                df_comp = pd.DataFrame([
                    {
                        "Model": name,
                        "Macro F1": m["macro_f1"],
                        "Balanced Accuracy": m["balanced_accuracy"],
                    }
                    for name, m in st.session_state["metrics"].items()
                ])
                df_melt = df_comp.melt(id_vars="Model", var_name="Metrik", value_name="Skor")
                fig_eval = px.bar(
                    df_melt,
                    x="Model",
                    y="Skor",
                    color="Metrik",
                    barmode="group",
                    text=df_melt["Skor"].map(lambda x: f"{x:.3f}"),
                    color_discrete_sequence=["#4f46e5", "#10b981"],
                )
                fig_eval.update_layout(
                    height=330,
                    yaxis_range=[0, 1.05],
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis_title="",
                )
                st.plotly_chart(fig_eval, use_container_width=True)
                st.markdown(
                    """
                    <div class="info-box">
                        Macro F1 memberi bobot setara pada setiap kelas. Balanced Accuracy merata-ratakan recall per kelas.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ==========================================
# HALAMAN 5: PREDIKSI CACAT
# ==========================================
elif page == "Prediksi Cacat":
    render_header(
        "INFERENCE",
        "Prediksi Cacat Produk",
        "Masukkan nilai fitur hasil inspeksi untuk memprediksi kategori cacat baja.",
    )

    if not st.session_state["loaded"]:
        st.info("Dataset belum dimuat. Upload dataset terlebih dahulu agar nama fitur dapat dikenali.")
    elif not st.session_state["best_model"]:
        st.info("Model belum dilatih. Latih model terlebih dahulu di halaman Pelatihan Model.")
    else:
        col_in, col_res = st.columns([1.4, 1])

        with col_in:
            with st.container(border=True):
                st.subheader("Input Fitur Inspeksi")
                st.caption(f"{st.session_state['features']} fitur dari dataset aktif")

                # Tombol bantu isi sampel dari dataset agar mudah diuji
                b_med, b_rnd = st.columns(2)
                if b_med.button("Isi Nilai Median Dataset", use_container_width=True):
                    st.session_state["prefill_values"] = (
                        st.session_state["X"].median(numeric_only=True).to_dict()
                    )
                    st.rerun()
                if b_rnd.button("Isi Sampel Acak dari Dataset", use_container_width=True):
                    sample_row = st.session_state["X"].sample(1).iloc[0].to_dict()
                    st.session_state["prefill_values"] = sample_row
                    st.rerun()

                with st.form("prediction_form"):
                    model_names = list(st.session_state["metrics"].keys())
                    default_idx = model_names.index(st.session_state["best_model"])
                    chosen_model = st.selectbox("Model prediksi", model_names, index=default_idx)

                    feat_names = st.session_state["feature_names"]
                    prefill = st.session_state["prefill_values"]
                    input_values = {}

                    cols_grid = st.columns(3)
                    for idx, fname in enumerate(feat_names):
                        default_val = float(prefill.get(fname, 0.0)) if pd.notna(prefill.get(fname, 0.0)) else 0.0
                        with cols_grid[idx % 3]:
                            input_values[fname] = st.number_input(
                                fname,
                                value=default_val,
                                format="%.4f",
                                key=f"inp_{fname}",
                            )

                    submitted = st.form_submit_button("✦ Jalankan Prediksi", type="primary", use_container_width=True)
                    if submitted:
                        input_df = pd.DataFrame([input_values])[feat_names]
                        clf = st.session_state["models"][chosen_model]
                        pred_class = clf.predict(input_df)[0]
                        prob = None
                        if hasattr(clf, "predict_proba"):
                            probas = clf.predict_proba(input_df)[0]
                            prob = float(np.max(probas))

                        st.session_state["prediction_result"] = {
                            "prediction": str(pred_class),
                            "model": chosen_model,
                            "probability": prob,
                        }

        with col_res:
            with st.container(border=True):
                st.subheader("Hasil Prediksi")
                st.caption("Kategori cacat yang diperkirakan model")

                res = st.session_state["prediction_result"]
                if res:
                    st.success("✓ Klasifikasi Berhasil")
                    st.markdown(
                        f"""
                        <div style="text-align:center;padding:1.25rem;background:#f8fafc;border-radius:12px;border:1px solid #e2e8f0;margin-bottom:1rem;">
                            <div style="font-size:0.75rem;font-weight:700;color:#6366f1;letter-spacing:0.08em;">HASIL KLASIFIKASI</div>
                            <div style="font-size:1.85rem;font-weight:800;color:#0f172a;margin:0.35rem 0;">{res['prediction']}</div>
                            <div style="font-size:0.85rem;color:#64748b;">Diprediksi menggunakan <b>{res['model']}</b></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if res["probability"] is not None:
                        st.write(f"**Probabilitas kelas teratas:** {res['probability']*100:.1f}%")
                        st.progress(min(max(res["probability"], 0.0), 1.0))
                else:
                    st.info("Belum ada prediksi. Isi nilai fitur inspeksi di sebelah kiri, lalu jalankan prediksi.")

                st.markdown(
                    """
                    <div class="info-box">
                        Probabilitas hanya ditampilkan jika algoritma menyediakan <code>predict_proba</code>. Nilai bukan jaminan kualitas produk.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ==========================================
# HALAMAN 6: ANALISIS FITUR
# ==========================================
elif page == "Analisis Fitur":
    col_fh, col_fbtn = st.columns([4, 1])
    with col_fh:
        render_header(
            "MODEL INTERPRETABILITY",
            "Analisis Fitur",
            "Identifikasi fitur inspeksi yang paling berpengaruh terhadap prediksi model.",
        )
    with col_fbtn:
        st.write("")
        if st.session_state["importance"] is not None:
            csv_imp = st.session_state["importance"].to_csv(index=False).encode("utf-8")
            st.download_button(
                "↓ Ekspor CSV",
                data=csv_imp,
                file_name="defectra_feature_importance.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with st.container(border=True):
        best_lbl = st.session_state["best_model"] or "Belum tersedia"
        st.subheader(f"Feature Importance ({best_lbl})")
        st.caption("Permutation importance menggunakan Macro F1 pada data testing")

        if st.session_state["importance"] is not None:
            top15 = st.session_state["importance"].head(15).iloc[::-1]
            fig_imp = px.bar(
                top15,
                x="importance",
                y="feature",
                orientation="h",
                text=top15["importance"].map(lambda x: f"{x:.4f}"),
                color="importance",
                color_continuous_scale="Indigo",
            )
            fig_imp.update_layout(
                height=440,
                coloraxis_showscale=False,
                margin=dict(l=10, r=20, t=10, b=10),
                xaxis_title="Penurunan Skor Macro F1",
                yaxis_title="",
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Analisis fitur belum tersedia. Latih model terlebih dahulu untuk menghitung permutation importance.")

    with st.container(border=True):
        st.subheader("Memahami Hasil Analisis")
        st.caption("Panduan interpretasi")
        st.markdown(
            """
            <div class="info-box">
                Permutation importance mengukur penurunan skor <b>Macro F1</b> ketika satu fitur diacak. Nilai lebih tinggi menunjukkan fitur tersebut lebih berpengaruh terhadap performa model pada data uji. Nilai negatif dapat berarti fitur tidak membantu atau menambah noise.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==========================================
# HALAMAN 7: RIWAYAT & LAPORAN
# ==========================================
elif page == "Riwayat & Laporan":
    render_header(
        "EXPERIMENT LOGS",
        "Riwayat & Laporan",
        "Ringkasan eksperimen dan unduhan hasil analisis.",
    )

    r_left, r_right = st.columns(2)

    with r_left:
        with st.container(border=True):
            st.subheader("Ringkasan Proyek")
            st.caption("Konfigurasi eksperimen aktif")
            best = st.session_state["best_model"]
            summary_items = {
                "Dataset": "Steel Plates Faults (UCI)",
                "Total data": str(st.session_state["rows"]) if st.session_state["loaded"] else "Belum dimuat",
                "Jumlah fitur": str(st.session_state["features"]) if st.session_state["loaded"] else "—",
                "Jumlah kelas": str(st.session_state["classes"]) if st.session_state["loaded"] else "—",
                "Model terbaik": best or "Belum dilatih",
            }
            if best:
                summary_items["Macro F1"] = f"{st.session_state['metrics'][best]['macro_f1']:.4f}"
                summary_items["Balanced Accuracy"] = f"{st.session_state['metrics'][best]['balanced_accuracy']:.4f}"

            st.dataframe(
                pd.DataFrame(list(summary_items.items()), columns=["Parameter", "Nilai"]),
                use_container_width=True,
                hide_index=True,
            )

    with r_right:
        with st.container(border=True):
            st.subheader("Ekspor Laporan")
            st.caption("Unduh hasil eksperimen dalam format CSV")

            if st.session_state["metrics"]:
                df_metrics_exp = pd.DataFrame.from_dict(st.session_state["metrics"], orient="index").reset_index()
                df_metrics_exp.rename(columns={"index": "model"}, inplace=True)
                st.download_button(
                    "↓ Unduh Metrik Evaluasi (CSV)",
                    data=df_metrics_exp.to_csv(index=False).encode("utf-8"),
                    file_name="defectra_model_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("↓ Unduh Metrik Evaluasi (CSV)", disabled=True, use_container_width=True)

            if st.session_state["importance"] is not None:
                st.download_button(
                    "↓ Unduh Feature Importance (CSV)",
                    data=st.session_state["importance"].to_csv(index=False).encode("utf-8"),
                    file_name="defectra_feature_importance.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.button("↓ Unduh Feature Importance (CSV)", disabled=True, use_container_width=True)

            st.markdown(
                """
                <div class="info-box">
                    Untuk laporan akademik, sertakan pembagian data, parameter model, confusion matrix, Macro F1, Balanced Accuracy, serta keterbatasan eksperimen.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.subheader("Status Eksperimen")
        st.caption("Progress workflow machine learning")
        w1, w2, w3, w4 = st.columns(4)
        statuses = [
            ("✓" if st.session_state["loaded"] else "01", "Dataset", "Dataset telah dimuat" if st.session_state["loaded"] else "Menunggu upload dataset"),
            ("✓" if st.session_state["metrics"] else "02", "Pelatihan model", "Tiga algoritma telah dilatih" if st.session_state["metrics"] else "Belum dijalankan"),
            ("✓" if st.session_state["confusion"] else "03", "Evaluasi", "Metrik dan confusion matrix tersedia" if st.session_state["confusion"] else "Menunggu hasil training"),
            ("✓" if st.session_state["importance"] is not None else "04", "Analisis fitur", "Permutation importance tersedia" if st.session_state["importance"] is not None else "Menunggu hasil training"),
        ]
        for col, (badge, st_title, st_desc) in zip([w1, w2, w3, w4], statuses):
            col.markdown(
                f"""
                <div class="step-card">
                    <span class="step-badge">{badge}</span>
                    <div style="font-weight:700;color:#0f172a;">{st_title}</div>
                    <div style="font-size:0.82rem;color:#64748b;margin-top:2px;">{st_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ==========================================
# FOOTER
# ==========================================
st.markdown(
    """
    <div class="footer-note">
        <span>© 2026 Defectra AI</span>
        <span>Steel Plate Defect Classification · Machine Learning Project</span>
    </div>
    """,
    unsafe_allow_html=True,
)
