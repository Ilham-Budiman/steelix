import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix, classification_report

# Konfigurasi Halaman
st.set_page_config(
    page_title="Defectra AI | Steel Plate Defect Classification",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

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

@st.cache_data
def generate_sample_data(n_samples=1000):
    """Membuat dataset sintetis menyerupai Steel Plates Faults (27 fitur, 7 target) jika user belum upload CSV."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(0, 1, size=(n_samples, len(FEATURE_COLS))), columns=FEATURE_COLS)
    
    # Membuat pola kelas yang dapat dipelajari model
    scores = np.zeros((n_samples, len(TARGET_COLS)))
    scores[:, 0] = X['X_Minimum'] * 1.5 + X['Edges_Index']
    scores[:, 1] = X['Y_Minimum'] * 1.4 - X['Pixels_Areas']
    scores[:, 2] = X['Sum_of_Luminosity'] * 1.6 + X['LogOfAreas']
    scores[:, 3] = X['Steel_Plate_Thickness'] * 1.3 + X['Empty_Index']
    scores[:, 4] = X['Square_Index'] * 1.5 - X['Luminosity_Index']
    scores[:, 5] = X['Outside_X_Index'] * 1.4 + X['Orientation_Index']
    scores[:, 6] = X['SigmoidOfAreas'] * 1.2 - X['Edges_Y_Index']
    scores += rng.normal(0, 0.8, size=scores.shape)
    
    labels = np.argmax(scores, axis=1)
    y_onehot = np.eye(len(TARGET_COLS), dtype=int)[labels]
    df_targets = pd.DataFrame(y_onehot, columns=TARGET_COLS)
    return pd.concat([X, df_targets], axis=1)

@st.cache_resource
def train_models(df, test_size=0.2, random_state=42):
    X = df[FEATURE_COLS]
    y = np.argmax(df[TARGET_COLS].values, axis=1)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        "Support Vector Machine (SVM)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=random_state)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=TARGET_COLS, output_dict=True)
        
        results[name] = {
            "model": model,
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "confusion_matrix": cm,
            "report": report,
            "y_pred": y_pred
        }
        
    return results, scaler, X_test, y_test

# Sidebar Navigasi & Upload Data
with st.sidebar:
    st.title("⚙️ Defectra AI")
    st.caption("Manufacturing Quality Inspection System")
    st.divider()
    
    uploaded_file = st.file_uploader("Upload Dataset (`faults.csv`)", type=["csv"])
    test_split = st.slider("Rasio Data Uji (Test Size)", 0.1, 0.4, 0.2, 0.05)
    
    st.divider()
    st.info("Jika belum mengunggah `faults.csv` (UCI Steel Plates Faults), sistem otomatis menggunakan data simulasi 27 fitur & 7 kelas cacat.")

# Load Data
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di CSV: {missing_cols}")
            st.stop()
        data_source = f"Dataset Terunggah ({uploaded_file.name})"
    except Exception as e:
        st.error(f"Gagal membaca file CSV: {e}")
        st.stop()
else:
    df = generate_sample_data(1200)
    data_source = "Dataset Simulasi Standar UCI (1.200 sampel)"

# Header Utama
st.markdown('<div class="main-header">Defectra AI — Steel Plate Defect Classification</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Sumber Data Aktif: <b>{data_source}</b> | Total Sampel: <b>{len(df)}</b> | Fitur: <b>27</b> | Kelas Cacat: <b>7</b></div>', unsafe_allow_html=True)

# Training Models
with st.spinner("Melatih model SVM, Random Forest, dan Gradient Boosting..."):
    results, scaler, X_test, y_test = train_models(df, test_size=test_split)

# Menentukan Model Terbaik berdasarkan Macro F1
best_model_name = max(results, key=lambda k: results[k]["macro_f1"])
best_metrics = results[best_model_name]

# KPI Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model Terbaik", best_model_name.split(" (")[0])
col2.metric("Macro F1-Score", f"{best_metrics['macro_f1']:.4f}")
col3.metric("Balanced Accuracy", f"{best_metrics['balanced_accuracy']:.4f}")
col4.metric("Jumlah Sampel Uji", f"{len(y_test)} pelat")

st.divider()

# Tabs Navigasi Utama
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Eksplorasi Dataset",
    "🏆 Perbandingan Model",
    "🎯 Confusion Matrix (7x7)",
    "🔍 Analisis Fitur",
    "🧪 Simulasi Prediksi"
])

# TAB 1: Dataset Exploration
with tab1:
    st.subheader("Distribusi Kelas Cacat Pelat Baja")
    class_counts = df[TARGET_COLS].sum().reset_index()
    class_counts.columns = ["Jenis Cacat", "Jumlah Sampel"]
    
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_dist = px.bar(
            class_counts, x="Jenis Cacat", y="Jumlah Sampel",
            color="Jenis Cacat", text="Jumlah Sampel",
            title="Distribusi 7 Target Cacat Manufaktur"
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)
    with c2:
        st.write("**Pratinjau 10 Baris Pertama Dataset:**")
        st.dataframe(df.head(10), use_container_width=True, height=360)

# TAB 2: Model Comparison
with tab2:
    st.subheader("Evaluasi Performa: SVM vs Random Forest vs Gradient Boosting")
    comp_data = []
    for name, res in results.items():
        comp_data.append({
            "Algoritma": name,
            "Macro F1-Score": round(res["macro_f1"], 4),
            "Balanced Accuracy": round(res["balanced_accuracy"], 4)
        })
    comp_df = pd.DataFrame(comp_data)
    
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.success(f"Rekomendasi Model: **{best_model_name}** unggul dengan Macro F1 sebesar **{best_metrics['macro_f1']:.4f}**.")
    with c2:
        comp_melted = comp_df.melt(id_vars="Algoritma", var_name="Metrik", value_name="Skor")
        fig_comp = px.bar(
            comp_melted, x="Algoritma", y="Skor", color="Metrik",
            barmode="group", text="Skor", range_y=[0, 1.05],
            title="Perbandingan Macro F1 & Balanced Accuracy"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# TAB 3: Confusion Matrix
with tab3:
    st.subheader("Matriks Kebingungan (7x7 Confusion Matrix)")
    selected_cm_model = st.selectbox("Pilih Model untuk Melihat Confusion Matrix:", list(results.keys()), index=list(results.keys()).index(best_model_name))
    cm = results[selected_cm_model]["confusion_matrix"]
    
    fig_cm = px.imshow(
        cm,
        labels=dict(x="Prediksi Model", y="Aktual (Ground Truth)", color="Jumlah"),
        x=TARGET_COLS,
        y=TARGET_COLS,
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {selected_cm_model}"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# TAB 4: Feature Importance
with tab4:
    st.subheader("Analisis Kepentingan Fitur Inspeksi (Feature Importance)")
    tree_model_choice = st.radio("Pilih Model Berbasis Pohon:", ["Random Forest", "Gradient Boosting"], horizontal=True)
    importances = results[tree_model_choice]["model"].feature_importances_
    
    feat_df = pd.DataFrame({
        "Fitur Inspeksi": FEATURE_COLS,
        "Tingkat Kepentingan": importances
    }).sort_values(by="Tingkat Kepentingan", ascending=True)
    
    fig_feat = px.bar(
        feat_df.tail(15), x="Tingkat Kepentingan", y="Fitur Inspeksi",
        orientation="h", title=f"Top 15 Fitur Paling Berpengaruh ({tree_model_choice})",
        color="Tingkat Kepentingan", color_continuous_scale="Viridis"
    )
    st.plotly_chart(fig_feat, use_container_width=True)

# TAB 5: Live Prediction Simulator
with tab5:
    st.subheader("Simulasi Prediksi Cacat Pelat Baja")
    pred_model_name = st.selectbox("Pilih Model Prediksi:", list(results.keys()), key="pred_select")
    
    col_btn1, col_btn2 = st.columns([1, 3])
    if "sample_input" not in st.session_state:
        st.session_state.sample_input = df[FEATURE_COLS].iloc[0].to_dict()
        
    if col_btn1.button("🎲 Acak Sampel Pelat"):
        rand_idx = np.random.randint(0, len(df))
        st.session_state.sample_input = df[FEATURE_COLS].iloc[rand_idx].to_dict()
        
    with st.form("prediction_form"):
        st.write("Sesuaikan parameter sensor inspeksi (menampilkan 9 parameter utama, sisanya menggunakan nilai sampel aktif):")
        cols = st.columns(3)
        updated_vals = st.session_state.sample_input.copy()
        
        for idx, feat in enumerate(FEATURE_COLS[:9]):
            with cols[idx % 3]:
                updated_vals[feat] = st.number_input(
                    feat, value=float(updated_vals[feat]), format="%.4f"
                )
        submit_pred = st.form_submit_button("🔍 Jalankan Klasifikasi Cacat")
        
    if submit_pred:
        input_df = pd.DataFrame([updated_vals])[FEATURE_COLS]
        input_scaled = scaler.transform(input_df)
        chosen_model = results[pred_model_name]["model"]
        
        pred_idx = chosen_model.predict(input_scaled)[0]
        pred_probs = chosen_model.predict_proba(input_scaled)[0]
        
        st.success(f"Hasil Deteksi Cacat: **{TARGET_COLS[pred_idx]}** (Keyakinan: **{pred_probs[pred_idx]*100:.2f}%**)")
        
        prob_df = pd.DataFrame({
            "Kelas Cacat": TARGET_COLS,
            "Probabilitas (%)": np.round(pred_probs * 100, 2)
        }).sort_values(by="Probabilitas (%)", ascending=False)
        
        fig_prob = px.bar(
            prob_df, x="Kelas Cacat", y="Probabilitas (%)",
            text="Probabilitas (%)", title="Distribusi Probabilitas Prediksi"
        )
        st.plotly_chart(fig_prob, use_container_width=True)
