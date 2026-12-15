import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    f1_score, balanced_accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, roc_curve, auc
)

# ==========================================
# 1. KONFIGURASI HALAMAN & ENTERPRISE CSS
# ==========================================
st.set_page_config(
    page_title="Defectra AI | Industrial Quality Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Import Modern Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 16px;
        padding: 24px 30px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.4);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #94A3B8;
        margin-top: 8px;
    }

    /* KPI Glass Cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #38BDF8;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    div[data-testid="metric-container"] label {
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #131C31;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 18px;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
    }

    /* QA Recommendation Box */
    .qa-card {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-left: 5px solid #10B981;
        padding: 16px 20px;
        border-radius: 12px;
        margin-top: 12px;
    }
    .qa-card-warn {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-left: 5px solid #F59E0B;
        padding: 16px 20px;
        border-radius: 12px;
        margin-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DEFINISI FITUR, TARGET & REKOMENDASI QA
# ==========================================
FEATURE_COLS = [
    'X_Minimum', 'X_Maximum', 'Y_Minimum', 'Y_Maximum', 'Pixels_Areas',
    'X_Perimeter', 'Y_Perimeter', 'Sum_of_Luminosity', 'Minimum_of_Luminosity',
    'Maximum_of_Luminosity', 'Length_of_Conveyer', 'TypeOfSteel_A300',
    'TypeOfSteel_A400', 'Steel_Plate_Thickness', 'Edges_Index', 'Empty_Index',
    'Square_Index', 'Outside_X_Index', 'Edges_X_Index', 'Edges_Y_Index',
    'Outside_Global_Index', 'LogOfAreas', 'Log_X_Index', 'Log_Y_Index',
    'Orientation_Index', 'Luminosity_Index', 'SigmoidOfAreas'
]

TARGET_COLS = [
    'Pastry', 'Z_Scratch', 'K_Scatch', 'Stains',
    'Dirtiness', 'Bumps', 'Other_Faults'
]

DEFECT_QA_GUIDE = {
    "Pastry": {
        "severity": "Tinggi (Surface Rolling Defect)",
        "action": "Periksa tekanan roll penggilingan (rolling mill) dan bersihkan residu kerak oksida pada permukaan pelat sebelum tahap annealing."
    },
    "Z_Scratch": {
        "severity": "Sedang - Tinggi (Mechanical Abrasion)",
        "action": "Inspeksi jalur konveyor dan pemandu mekanis (guide rollers) dari gesekan logam tajam; lakukan pemolesan ulang permukaan."
    },
    "K_Scatch": {
        "severity": "Tinggi (Deep Linear Scratch)",
        "action": "Hentikan sementara jalur transfer pelat pada batch terkait, cek ketegangan roller, dan alihkan pelat ke jalur re-grinding."
    },
    "Stains": {
        "severity": "Rendah - Sedang (Chemical / Fluid Residue)",
        "action": "Evaluasi sistem penyemprotan cairan pendingin (coolant) dan pastikan unit pengering udara (air knife) beroperasi optimal."
    },
    "Dirtiness": {
        "severity": "Rendah (Surface Contamination)",
        "action": "Lakukan pencucian ulang (acid pickling / degreasing) pada permukaan baja dan periksa filter ruang inspeksi."
    },
    "Bumps": {
        "severity": "Tinggi (Structural / Sub-surface Inclusion)",
        "action": "Periksa kebersihan roller dari partikel asing yang menempel dan audit kualitas billet baja mentah dari tungku peleburan."
    },
    "Other_Faults": {
        "severity": "Perlu Verifikasi Manual (Anomali Kompleks)",
        "action": "Tandai pelat untuk inspeksi visual oleh Senior QC Engineer dan rekam citra mikroskopis untuk pembaruan dataset latih."
    }
}

# ==========================================
# 3. GENERATOR DATA & ENGINE TRAINING ML
# ==========================================
@st.cache_data
def generate_realistic_steel_data(n_samples=1500):
    """Membuat dataset sintetis terstruktur menyerupai karakteristik UCI Steel Plates Faults."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(0, 1, size=(n_samples, len(FEATURE_COLS))), columns=FEATURE_COLS)
    
    # Menyesuaikan fitur biner & skala fisik agar realistis
    steel_type = rng.choice([0, 1], size=n_samples, p=[0.4, 0.6])
    X['TypeOfSteel_A300'] = steel_type
    X['TypeOfSteel_A400'] = 1 - steel_type
    X['Steel_Plate_Thickness'] = np.round(rng.uniform(40, 300, size=n_samples), 1)
    X['Length_of_Conveyer'] = np.round(rng.uniform(1200, 1700, size=n_samples), 0)

    # Sinyal klasifikasi non-linear agar tiap algoritma menunjukkan karakteristik performa berbeda
    scores = np.zeros((n_samples, len(TARGET_COLS)))
    scores[:, 0] = 1.6 * X['X_Minimum'] + 1.2 * X['Edges_Index'] - 0.7 * X['Square_Index']
    scores[:, 1] = 1.5 * X['Y_Minimum'] - 1.3 * X['Pixels_Areas'] + 0.8 * X['TypeOfSteel_A300']
    scores[:, 2] = 1.8 * X['Sum_of_Luminosity'] + 1.1 * X['LogOfAreas'] - 0.6 * X['Empty_Index']
    scores[:, 3] = 0.012 * X['Steel_Plate_Thickness'] + 1.5 * X['Empty_Index'] - 1.1 * X['Luminosity_Index']
    scores[:, 4] = 1.6 * X['Square_Index'] - 1.4 * X['Luminosity_Index'] + 0.9 * X['Edges_X_Index']
    scores[:, 5] = 1.5 * X['Outside_X_Index'] + 1.3 * X['Orientation_Index'] + 0.7 * X['Log_X_Index']
    scores[:, 6] = 1.4 * X['SigmoidOfAreas'] - 1.2 * X['Edges_Y_Index'] + 0.8 * X['Outside_Global_Index']
    scores += rng.normal(0, 0.75, size=scores.shape)

    labels = np.argmax(scores, axis=1)
    y_onehot = np.eye(len(TARGET_COLS), dtype=int)[labels]
    df_targets = pd.DataFrame(y_onehot, columns=TARGET_COLS)
    return pd.concat([X, df_targets], axis=1)

@st.cache_resource
def train_all_models(df, test_size, svm_c, rf_trees, gb_trees, gb_lr):
    X = df[FEATURE_COLS]
    y = np.argmax(df[TARGET_COLS].values, axis=1)
    y_bin = label_binarize(y, classes=list(range(len(TARGET_COLS))))

    X_train, X_test, y_train, y_test, _, y_test_bin = train_test_split(
        X, y, y_bin, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Support Vector Machine (SVM)": SVC(
            C=svm_c, kernel="rbf", probability=True, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=rf_trees, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=gb_trees, learning_rate=gb_lr, random_state=42
        )
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)

        macro_f1 = f1_score(y_test, y_pred, average="macro")
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
        cm = confusion_matrix(y_test, y_pred)
        report_dict = classification_report(y_test, y_pred, target_names=TARGET_COLS, output_dict=True)

        results[name] = {
            "model": model,
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "report": report_dict,
            "y_pred": y_pred,
            "y_prob": y_prob
        }

    return results, scaler, X_test, y_test, y_test_bin

# ==========================================
# 4. SIDEBAR KONTROL & TUNING PARAMETER
# ==========================================
with st.sidebar:
    st.markdown("## 🛡️ DEFECTRA AI")
    st.caption("Enterprise Steel Plate Defect Analytics v2.0")
    st.divider()

    st.markdown("### 📂 1. Sumber Dataset")
    uploaded_file = st.file_uploader(
        "Unggah Dataset Berlabel (`faults.csv`)",
        type=["csv"],
        help="Dataset UCI Steel Plates Faults dengan 27 fitur & 7 kolom target one-hot."
    )

    st.markdown("### ⚙️ 2. Konfigurasi Training & Tuning")
    test_split = st.slider("Rasio Data Uji (Test Split)", 0.10, 0.40, 0.20, 0.05)

    with st.expander("🎛️ Hyperparameter Tuning", expanded=False):
        svm_c = st.select_slider("SVM Regularization (C)", options=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], value=1.0)
        rf_trees = st.slider("Random Forest Estimators", 50, 300, 150, 25)
        gb_trees = st.slider("Gradient Boosting Estimators", 50, 250, 100, 25)
        gb_lr = st.select_slider("GB Learning Rate", options=[0.01, 0.05, 0.1, 0.2], value=0.1)

    st.divider()
    st.markdown("### 📌 Spesifikasi Sistem")
    st.info(
        "**Metrik Utama:**\n"
        "- Macro F1-Score (Imbalance-Safe)\n"
        "- Balanced Accuracy\n"
        "- Multi-Class ROC-AUC (OvR)"
    )

# ==========================================
# 5. LOAD DATA & EKSEKUSI PIPELINE
# ==========================================
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
        if missing_cols:
            st.error(f"Struktur CSV tidak sesuai. Kolom yang hilang: `{missing_cols}`")
            st.stop()
        data_label = f"Dataset Produksi ({uploaded_file.name})"
    except Exception as e:
        st.error(f"Terjadi kesalahan saat membaca CSV: {e}")
        st.stop()
else:
    df = generate_realistic_steel_data(1500)
    data_label = "Simulasi Standar UCI Steel Plates (1.500 Sampel)"

with st.spinner("Menjalankan pipeline preprocessing & melatih 3 model klasifikasi..."):
    results, scaler, X_test, y_test, y_test_bin = train_all_models(
        df, test_split, svm_c, rf_trees, gb_trees, gb_lr
    )

best_model_name = max(results, key=lambda k: results[k]["macro_f1"])
best_res = results[best_model_name]

# ==========================================
# 6. HERO HEADER & EXECUTIVE KPI CARDS
# ==========================================
st.markdown(f"""
<div class="hero-box">
    <div class="hero-badge">● INDUSTRIAL AI QUALITY ASSURANCE SYSTEM</div>
    <div class="hero-title">Defectra AI — Manufacturing Defect Intelligence</div>
    <div class="hero-subtitle">
        Sumber Data Aktif: <b>{data_label}</b> &nbsp;|&nbsp;
        Dimensi: <b>{len(df):,} Pelat × 27 Sensor</b> &nbsp;|&nbsp;
        Target: <b>7 Kelas Cacat Baja</b>
    </div>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("🏆 Model Terbaik", best_model_name.split(" (")[0], delta="Optimal Macro F1")
k2.metric("🎯 Macro F1-Score", f"{best_res['macro_f1']:.4f}", delta=f"{(best_res['macro_f1']*100):.1f}% Efektivitas")
k3.metric("⚖️ Balanced Accuracy", f"{best_res['balanced_accuracy']:.4f}", delta="Tahan Imbalance")
k4.metric("📈 Macro ROC-AUC", f"{best_res['roc_auc']:.4f}", delta=f"{len(y_test)} Sampel Uji")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 7. TABS WORKSPACE PROFESIONAL (6 MODUL)
# ==========================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Eksplorasi & Audit Data",
    "🏆 Benchmark & ROC Curve",
    "🎯 Confusion Matrix & Laporan",
    "🔍 Analisis Fitur Sensor",
    "🧪 Simulasi Pelat Tunggal",
    "📦 Inspeksi Massal (Batch CSV)"
])

# ------------------------------------------
# TAB 1: EKSPLORASI & AUDIT DATA
# ------------------------------------------
with tab1:
    st.subheader("Audit Kualitas Data & Distribusi Kelas Cacat")
    
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Baris Data", f"{len(df):,}")
    a2.metric("Missing Values", f"{int(df.isnull().sum().sum())}")
    a3.metric("Baja Tipe A300", f"{int(df['TypeOfSteel_A300'].sum()):,} pelat")
    a4.metric("Baja Tipe A400", f"{int(df['TypeOfSteel_A400'].sum()):,} pelat")

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        class_counts = df[TARGET_COLS].sum().reset_index()
        class_counts.columns = ["Kelas Cacat", "Jumlah"]
        class_counts["Persentase (%)"] = (class_counts["Jumlah"] / len(df) * 100).round(2)

        fig_bar = px.bar(
            class_counts, x="Kelas Cacat", y="Jumlah",
            color="Kelas Cacat", text="Persentase (%)",
            title="Distribusi Frekuensi 7 Jenis Cacat Pelat Baja",
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_bar.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_bar.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        st.markdown("**Korelasi Antar-Fitur Geometris & Luminositas Utama**")
        selected_corr_feats = [
            'Pixels_Areas', 'X_Perimeter', 'Y_Perimeter', 'Sum_of_Luminosity',
            'Steel_Plate_Thickness', 'Edges_Index', 'Square_Index', 'Luminosity_Index'
        ]
        corr_matrix = df[selected_corr_feats].corr()
        fig_corr = px.imshow(
            corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
            title="Heatmap Korelasi Sensor Utama", template="plotly_dark"
        )
        fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("🔎 Lihat Sampel Raw Dataset & Statistik Deskriptif"):
        st.dataframe(df.head(15), use_container_width=True)
        st.dataframe(df[FEATURE_COLS].describe().T[['mean', 'std', 'min', 'max']], use_container_width=True)

# ------------------------------------------
# TAB 2: BENCHMARK & MULTI-CLASS ROC CURVE
# ------------------------------------------
with tab2:
    st.subheader("Komparasi Performa Algoritma Machine Learning")
    
    comp_rows = []
    for name, res in results.items():
        comp_rows.append({
            "Algoritma": name,
            "Macro F1-Score": round(res["macro_f1"], 4),
            "Balanced Accuracy": round(res["balanced_accuracy"], 4),
            "Macro ROC-AUC": round(res["roc_auc"], 4)
        })
    comp_df = pd.DataFrame(comp_rows)

    col_m1, col_m2 = st.columns([1, 1.3])
    with col_m1:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.success(
            f"**Kesimpulan Evaluasi:** Model **{best_model_name}** memberikan keseimbangan terbaik "
            f"antar seluruh kelas cacat dengan **Macro F1 = {best_res['macro_f1']:.4f}** dan **ROC-AUC = {best_res['roc_auc']:.4f}**."
        )
        
        comp_melt = comp_df.melt(id_vars="Algoritma", var_name="Metrik", value_name="Nilai")
        fig_comp = px.bar(
            comp_melt, x="Algoritma", y="Nilai", color="Metrik",
            barmode="group", text="Nilai", range_y=[0, 1.12],
            title="Perbandingan Tiga Metrik Evaluasi Utama",
            template="plotly_dark",
            color_discrete_sequence=["#38BDF8", "#10B981", "#A855F7"]
        )
        fig_comp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_m2:
        roc_model_choice = st.selectbox("Pilih Model untuk Kurva ROC (One-vs-Rest):", list(results.keys()))
        y_prob_sel = results[roc_model_choice]["y_prob"]
        
        fig_roc = go.Figure()
        colors = px.colors.qualitative.Bold
        for i, class_name in enumerate(TARGET_COLS):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob_sel[:, i])
            roc_val = auc(fpr, tpr)
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{class_name} (AUC = {roc_val:.3f})",
                line=dict(width=2.3, color=colors[i % len(colors)])
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random Baseline", line=dict(dash="dash", color="#64748B")
        ))
        fig_roc.update_layout(
            title=f"Multi-Class ROC Curve — {roc_model_choice}",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=480
        )
        st.plotly_chart(fig_roc, use_container_width=True)

# ------------------------------------------
# TAB 3: CONFUSION MATRIX & CLASSIFICATION REPORT
# ------------------------------------------
with tab3:
    st.subheader("Evaluasi Detail per Kelas Cacat (7×7 Matrix & Report)")
    cm_model = st.selectbox(
        "Pilih Model Evaluasi:",
        list(results.keys()),
        index=list(results.keys()).index(best_model_name),
        key="cm_model_box"
    )
    
    c_cm1, c_cm2 = st.columns([1.2, 1])
    with c_cm1:
        cm_data = results[cm_model]["confusion_matrix"]
        fig_cm = px.imshow(
            cm_data,
            labels=dict(x="Prediksi Model", y="Label Aktual", color="Jumlah"),
            x=TARGET_COLS, y=TARGET_COLS, text_auto=True,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix (7×7) — {cm_model}",
            template="plotly_dark"
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=480)
        st.plotly_chart(fig_cm, use_container_width=True)

    with c_cm2:
        st.markdown(f"**Classification Report ({cm_model})**")
        rep_df = pd.DataFrame(results[cm_model]["report"]).T.loc[TARGET_COLS, ["precision", "recall", "f1-score", "support"]]
        rep_df["precision"] = rep_df["precision"].round(4)
        rep_df["recall"] = rep_df["recall"].round(4)
        rep_df["f1-score"] = rep_df["f1-score"].round(4)
        rep_df["support"] = rep_df["support"].astype(int)
        st.dataframe(rep_df, use_container_width=True, height=320)

        csv_rep = rep_df.to_csv().encode("utf-8")
        st.download_button(
            label="📥 Download Laporan Evaluasi (.CSV)",
            data=csv_rep,
            file_name=f"defectra_report_{cm_model.replace(' ', '_').lower()}.csv",
            mime="text/csv"
        )

# ------------------------------------------
# TAB 4: ANALISIS FITUR SENSOR
# ------------------------------------------
with tab4:
    st.subheader("Analisis Kontribusi 27 Fitur Inspeksi Fisik & Optik")
    f_col1, f_col2 = st.columns([1.4, 1])

    with f_col1:
        tree_choice = st.radio("Pilih Model Tree-Based:", ["Random Forest", "Gradient Boosting"], horizontal=True)
        imp_vals = results[tree_choice]["model"].feature_importances_
        feat_imp_df = pd.DataFrame({
            "Fitur Sensor": FEATURE_COLS,
            "Skor Kepentingan": imp_vals
        }).sort_values(by="Skor Kepentingan", ascending=True)

        fig_imp = px.bar(
            feat_imp_df.tail(15), x="Skor Kepentingan", y="Fitur Sensor",
            orientation="h", title=f"Top 15 Fitur Paling Berpengaruh ({tree_choice})",
            color="Skor Kepentingan", color_continuous_scale="Tealgrn",
            template="plotly_dark"
        )
        fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=500)
        st.plotly_chart(fig_imp, use_container_width=True)

    with f_col2:
        st.markdown("**Distribusi Nilai Fitur per Jenis Cacat**")
        chosen_feat_box = st.selectbox("Pilih Fitur untuk Diinspeksi:", FEATURE_COLS, index=4)
        df_plot = df.copy()
        df_plot["Jenis_Cacat"] = [TARGET_COLS[i] for i in np.argmax(df[TARGET_COLS].values, axis=1)]

        fig_box = px.box(
            df_plot, x="Jenis_Cacat", y=chosen_feat_box, color="Jenis_Cacat",
            title=f"Sebaran Nilai `{chosen_feat_box}` pada Tiap Cacat",
            template="plotly_dark"
        )
        fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=450)
        st.plotly_chart(fig_box, use_container_width=True)

# ------------------------------------------
# TAB 5: SIMULASI PREDIKSI PELAT TUNGGAL
# ------------------------------------------
with tab5:
    st.subheader("Simulasi Inspeksi Pelat Baja Real-Time & Rekomendasi QA")
    
    s_top1, s_top2 = st.columns([1.5, 1])
    with s_top1:
        sim_model_name = st.selectbox("Pilih Model AI Aktif:", list(results.keys()), key="sim_model")
    with s_top2:
        st.markdown("<br>", unsafe_allow_html=True)
        if "sim_sample" not in st.session_state:
            st.session_state.sim_sample = df[FEATURE_COLS].iloc[0].to_dict()
        if st.button("🎲 Muat Sampel Pelat Acak dari Lini Produksi", use_container_width=True):
            r_idx = np.random.randint(0, len(df))
            st.session_state.sim_sample = df[FEATURE_COLS].iloc[r_idx].to_dict()

    with st.form("single_plate_form"):
        st.markdown("**Parameter Sensor Utama (9 Fitur Kunci Dapat Disesuaikan Manual):**")
        grid = st.columns(3)
        current_inputs = st.session_state.sim_sample.copy()
        for i, feat in enumerate(FEATURE_COLS[:9]):
            with grid[i % 3]:
                current_inputs[feat] = st.number_input(
                    feat, value=float(current_inputs[feat]), format="%.4f"
                )
        run_sim = st.form_submit_button("🚀 Jalankan Diagnosis Cacat Pelat", use_container_width=True)

    if run_sim:
        in_df = pd.DataFrame([current_inputs])[FEATURE_COLS]
        in_scaled = scaler.transform(in_df)
        active_model = results[sim_model_name]["model"]

        pred_class_idx = active_model.predict(in_scaled)[0]
        pred_probs = active_model.predict_proba(in_scaled)[0]
        detected_defect = TARGET_COLS[pred_class_idx]
        confidence = pred_probs[pred_class_idx] * 100

        res_c1, res_c2 = st.columns([1.1, 1])
        with res_c1:
            st.markdown(f"""
            <div class="qa-card-warn">
                <h4 style="margin:0; color:#FBBF24;">⚠️ Terdeteksi Cacat: {detected_defect}</h4>
                <p style="margin:6px 0 0 0; color:#E2E8F0;">
                    Tingkat Keyakinan Model: <b>{confidence:.2f}%</b> &nbsp;|&nbsp;
                    Klasifikasi: <b>{DEFECT_QA_GUIDE[detected_defect]['severity']}</b>
                </p>
            </div>
            <div class="qa-card">
                <h5 style="margin:0; color:#34D399;">🛠️ Rekomendasi Tindakan Quality Assurance (QA)</h5>
                <p style="margin:6px 0 0 0; color:#E2E8F0; font-size:0.95rem;">
                    {DEFECT_QA_GUIDE[detected_defect]['action']}
                </p>
            </div>
            """, unsafe_allow_html=True)

            prob_df = pd.DataFrame({
                "Jenis Cacat": TARGET_COLS,
                "Probabilitas (%)": np.round(pred_probs * 100, 2)
            }).sort_values(by="Probabilitas (%)", ascending=True)

            fig_prob = px.bar(
                prob_df, x="Probabilitas (%)", y="Jenis Cacat", orientation="h",
                text="Probabilitas (%)", title="Distribusi Probabilitas 7 Kelas Cacat",
                template="plotly_dark", color="Probabilitas (%)", color_continuous_scale="Blues"
            )
            fig_prob.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
            st.plotly_chart(fig_prob, use_container_width=True)

        with res_c2:
            # Radar chart profil 6 sensor pertama yang dinormalisasi
            radar_feats = FEATURE_COLS[:6]
            scaled_vals = in_scaled[0][:6]
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=scaled_vals, theta=radar_feats, fill="toself",
                name="Profil Sensor Pelat", line_color="#38BDF8"
            ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[-3, 3])),
                showlegend=False,
                title="Profil Penyimpangan Sensor (Z-Score Radar)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=480
            )
            st.plotly_chart(fig_radar, use_container_width=True)

# ------------------------------------------
# TAB 6: INSPEKSI MASSAL (BATCH CSV)
# ------------------------------------------
with tab6:
    st.subheader("Batch Quality Inspection (Prediksi Massal via CSV)")
    st.write("Unggah file CSV berisi data sensor pelat baja baru (minimal memiliki 27 kolom fitur) untuk mendapatkan hasil klasifikasi otomatis secara massal.")

    b_col1, b_col2 = st.columns([1, 2])
    with b_col1:
        # Sediakan template CSV untuk diunduh user
        sample_template = df[FEATURE_COLS].head(25)
        st.download_button(
            label="📄 Download Contoh File Input Batch (25 Pelat)",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="contoh_batch_inspeksi_pelat.csv",
            mime="text/csv"
        )
        batch_model_name = st.selectbox("Pilih Model untuk Batch:", list(results.keys()), key="batch_model")

    with b_col2:
        batch_file = st.file_uploader("Upload File CSV Inspeksi Baru", type=["csv"], key="batch_uploader")

    if batch_file is not None:
        try:
            batch_df = pd.read_csv(batch_file)
            missing_b = [c for c in FEATURE_COLS if c not in batch_df.columns]
            if missing_b:
                st.error(f"File batch kekurangan kolom fitur berikut: `{missing_b}`")
            else:
                X_batch_scaled = scaler.transform(batch_df[FEATURE_COLS])
                b_model = results[batch_model_name]["model"]
                b_preds = b_model.predict(X_batch_scaled)
                b_probs = b_model.predict_proba(X_batch_scaled)

                out_df = batch_df.copy()
                out_df.insert(0, "Prediksi_Cacat", [TARGET_COLS[i] for i in b_preds])
                out_df.insert(1, "Confidence_Score (%)", np.round(np.max(b_probs, axis=1) * 100, 2))
                out_df.insert(2, "Rekomendasi_QA", [DEFECT_QA_GUIDE[TARGET_COLS[i]]["action"] for i in b_preds])

                st.success(f"Berhasil menginspeksi **{len(out_df)} pelat baja** menggunakan **{batch_model_name}**!")
                st.dataframe(out_df.head(20), use_container_width=True)

                st.download_button(
                    label="📥 Download Hasil Lengkap Inspeksi Batch (.CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_inspeksi_defectra_ai.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Gagal memproses file batch: {e}")
