import os, io, json, uuid, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
from werkzeug.utils import secure_filename
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                             confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance
import joblib

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
MODEL_DIR = ROOT / "models"
UPLOAD_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-in-production")
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
ALLOWED = {"csv"}
TARGET_ALIASES = {
    "pastry": "Pastry", "z_scratch": "Z_Scratch", "z scratch": "Z_Scratch",
    "k_scatch": "K_Scatch", "k_scratch": "K_Scatch", "k scatch": "K_Scatch",
    "stains": "Stains", "dirtiness": "Dirtiness", "bumps": "Bumps",
    "other_faults": "Other_Faults", "other faults": "Other_Faults"
}
CLASS_NAMES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
DATA_FILE = ROOT / "data" / "steel_plates_faults.csv"
DATA_FILE.parent.mkdir(exist_ok=True)

state = {"df": None, "X": None, "y": None, "feature_names": [], "target_name": "Class",
         "source": None, "models": {}, "metrics": {}, "best_model": None,
         "confusion": None, "class_names": [], "importance": [], "split_info": {}}

def clean_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    return df

def find_target_columns(df):
    normalized = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    found = []
    for key, canonical in TARGET_ALIASES.items():
        key2 = key.replace(" ", "_")
        if key2 in normalized and normalized[key2] not in found:
            found.append(normalized[key2])
    return found

def prepare_dataset(df):
    df = clean_columns(df)
    target_cols = find_target_columns(df)
    if len(target_cols) >= 2:
        target_matrix = df[target_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        # The UCI file represents the seven fault labels as indicator columns.
        # For rows with more than one active label, retain the first active label
        # in the canonical class order to make this a single-label classification task.
        ordered_cols = []
        for name in CLASS_NAMES:
            for col in target_cols:
                if col.lower().replace(" ", "_") == name.lower():
                    ordered_cols.append(col)
        ordered_cols += [c for c in target_cols if c not in ordered_cols]
        target_matrix = target_matrix[ordered_cols]
        active = target_matrix.to_numpy()
        row_sum = active.sum(axis=1)
        keep = row_sum > 0
        y_labels = []
        for row in active[keep]:
            idx = int(np.argmax(row))
            y_labels.append(str(ordered_cols[idx]))
        Xdf = df.loc[keep].drop(columns=target_cols)
        y = pd.Series(y_labels, index=Xdf.index, name="Class")
    else:
        target = None
        for candidate in ["Class", "class", "Fault", "fault", "Target", "target", "label", "Label"]:
            if candidate in df.columns:
                target = candidate
                break
        if target is None:
            # Some CSV exports put the class label in the final column.
            target = df.columns[-1]
        y = df[target].astype(str)
        Xdf = df.drop(columns=[target])
    Xdf = Xdf.apply(pd.to_numeric, errors="coerce")
    # Remove columns that are entirely empty or non-numeric after conversion.
    Xdf = Xdf.dropna(axis=1, how="all")
    # Remove rows with missing target values; median imputation handles feature gaps.
    valid = y.notna()
    Xdf, y = Xdf.loc[valid], y.loc[valid]
    if Xdf.shape[1] < 1:
        raise ValueError("Dataset harus memiliki kolom fitur numerik dan satu target kelas.")
    if y.nunique() < 2:
        raise ValueError("Target harus memiliki minimal dua kelas.")
    return Xdf, y.astype(str), df

def get_dataset():
    if state["X"] is not None:
        return state["X"], state["y"]
    if DATA_FILE.exists():
        df = pd.read_csv(DATA_FILE)
        X, y, original = prepare_dataset(df)
        set_dataset(X, y, original, "File dataset lokal")
        return X, y
    raise ValueError("Dataset belum tersedia. Unggah file CSV Steel Plates Faults pada halaman Dataset.")

def set_dataset(X, y, original, source):
    state.update({"df": original, "X": X, "y": y, "feature_names": list(X.columns),
                  "target_name": str(y.name or "Class"), "source": source,
                  "models": {}, "metrics": {}, "best_model": None,
                  "confusion": None, "class_names": sorted(y.unique().tolist()),
                  "importance": [], "split_info": {}})
    return X, y

def load_uci_dataset():
    # Optional convenience loader. The CSV upload path remains available for offline hosting.
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=198)
    features = ds.data.features.copy()
    targets = ds.data.targets.copy()
    combined = pd.concat([features, targets], axis=1)
    X, y, original = prepare_dataset(combined)
    set_dataset(X, y, original, "UCI Machine Learning Repository (ID 198)")
    original.to_csv(DATA_FILE, index=False)
    return X, y

def train_models(test_size=0.2, random_state=42):
    X, y = get_dataset()
    counts = y.value_counts()
    if counts.min() < 2:
        raise ValueError("Setiap kelas perlu minimal 2 baris agar stratified split dapat dilakukan.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    estimators = {
        "SVM": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, class_weight="balanced"))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=random_state, n_jobs=-1))
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingClassifier(random_state=random_state))
        ])
    }
    metrics, fitted = {}, {}
    for name, estimator in estimators.items():
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        metrics[name] = {
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "accuracy": float(accuracy_score(y_test, pred))
        }
        fitted[name] = estimator
        joblib.dump(estimator, MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib"))
    best_name = max(metrics, key=lambda n: metrics[n]["macro_f1"])
    best = fitted[best_name]
    predictions = best.predict(X_test)
    labels = sorted(pd.Series(y).unique().tolist())
    cm = confusion_matrix(y_test, predictions, labels=labels).tolist()
    # Permutation importance gives a model-agnostic feature ranking.
    try:
        perm = permutation_importance(best, X_test, y_test, n_repeats=5,
                                      random_state=random_state, scoring="f1_macro", n_jobs=-1)
        importance = sorted(
            [{"feature": str(f), "importance": float(v)}
             for f, v in zip(X.columns, perm.importances_mean)],
            key=lambda z: z["importance"], reverse=True
        )
    except Exception:
        importance = []
    state.update({"models": fitted, "metrics": metrics, "best_model": best_name,
                  "confusion": {"labels": labels, "matrix": cm},
                  "class_names": labels, "importance": importance,
                  "split_info": {"train": len(X_train), "test": len(X_test),
                                 "test_size": test_size, "random_state": random_state}})
    return metrics

def dashboard_data():
    X, y = state["X"], state["y"]
    if X is None:
        return {"loaded": False}
    return {
        "loaded": True, "rows": int(len(X)), "features": int(X.shape[1]),
        "classes": int(y.nunique()), "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "source": state["source"], "best_model": state["best_model"],
        "metrics": state["metrics"], "confusion": state["confusion"],
        "importance": state["importance"], "class_names": state["class_names"],
        "split_info": state["split_info"]
    }

@app.route("/")
def index():
    return render_template("index.html", page="dashboard", data=dashboard_data(),
                           class_names=CLASS_NAMES)

@app.route("/page/<page>")
def page(page):
    allowed = {"dashboard", "dataset", "training", "evaluation", "prediction", "features", "reports"}
    if page not in allowed:
        return redirect(url_for("index"))
    return render_template("index.html", page=page, data=dashboard_data(),
                           class_names=CLASS_NAMES)

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("dataset")
    if not file or not file.filename:
        flash("Pilih file CSV terlebih dahulu.", "error")
        return redirect(url_for("page", page="dataset"))
    if Path(file.filename).suffix.lower() != ".csv":
        flash("Format file harus CSV.", "error")
        return redirect(url_for("page", page="dataset"))
    try:
        df = pd.read_csv(file)
        X, y, original = prepare_dataset(df)
        set_dataset(X, y, original, secure_filename(file.filename))
        original.to_csv(DATA_FILE, index=False)
        flash(f"Dataset berhasil dimuat: {len(X)} baris, {X.shape[1]} fitur, {y.nunique()} kelas.", "success")
    except Exception as e:
        flash(f"Gagal membaca dataset: {e}", "error")
    return redirect(url_for("page", page="dataset"))

@app.route("/load-uci", methods=["POST"])
def load_uci():
    try:
        load_uci_dataset()
        flash("Dataset UCI Steel Plates Faults berhasil dimuat.", "success")
    except Exception as e:
        flash(f"Tidak dapat mengambil dataset UCI otomatis: {e}. Silakan unggah CSV secara manual.", "error")
    return redirect(url_for("page", page="dataset"))

@app.route("/train", methods=["POST"])
def train():
    try:
        test_size = float(request.form.get("test_size", "0.2"))
        if not 0.1 <= test_size <= 0.4:
            raise ValueError("Test size harus antara 10% sampai 40%.")
        metrics = train_models(test_size=test_size)
        best = state["best_model"]
        flash(f"Training selesai. Model terbaik berdasarkan Macro F1: {best} ({metrics[best]['macro_f1']:.3f}).", "success")
    except Exception as e:
        flash(f"Training gagal: {e}", "error")
    return redirect(url_for("page", page="training"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        X, y = get_dataset()
        if not state["models"]:
            raise ValueError("Latih model terlebih dahulu pada halaman Pelatihan Model.")
        model_name = request.form.get("model") or state["best_model"]
        if model_name not in state["models"]:
            model_name = state["best_model"]
        row = {}
        for feature in state["feature_names"]:
            raw = request.form.get("f_" + feature)
            if raw is None or raw.strip() == "":
                raise ValueError(f"Nilai fitur {feature} belum diisi.")
            row[feature] = float(raw)
        sample = pd.DataFrame([row], columns=state["feature_names"])
        model = state["models"][model_name]
        predicted = str(model.predict(sample)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            try:
                probability = float(np.max(model.predict_proba(sample)[0]))
            except Exception:
                pass
        result = {"prediction": predicted, "model": model_name,
                  "probability": probability, "features": row}
        session_file = ROOT / "last_prediction.json"
        session_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        flash(f"Prediksi selesai: {predicted}.", "success")
        return render_template("index.html", page="prediction", data=dashboard_data(),
                               class_names=CLASS_NAMES, prediction=result)
    except Exception as e:
        flash(f"Prediksi tidak dapat dilakukan: {e}", "error")
        return redirect(url_for("page", page="prediction"))

@app.route("/api/state")
def api_state():
    d = dashboard_data()
    d.update({"feature_names": state["feature_names"], "metrics": state["metrics"],
              "best_model": state["best_model"], "confusion": state["confusion"],
              "importance": state["importance"], "class_names": state["class_names"],
              "split_info": state["split_info"]})
    return jsonify(d)

@app.route("/export/metrics")
def export_metrics():
    if not state["metrics"]:
        flash("Belum ada hasil evaluasi untuk diekspor.", "error")
        return redirect(url_for("page", page="reports"))
    df = pd.DataFrame(state["metrics"]).T.reset_index().rename(columns={"index": "Model"})
    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return send_file(output, mimetype="text/csv", as_attachment=True,
                     download_name="defectra_model_metrics.csv")

@app.route("/export/importance")
def export_importance():
    if not state["importance"]:
        flash("Belum ada analisis fitur. Latih model terlebih dahulu.", "error")
        return redirect(url_for("page", page="features"))
    output = io.BytesIO()
    pd.DataFrame(state["importance"]).to_csv(output, index=False)
    output.seek(0)
    return send_file(output, mimetype="text/csv", as_attachment=True,
                     download_name="defectra_feature_importance.csv")

@app.context_processor
def inject_globals():
    return {"app_name": "Defectra AI", "feature_names": state["feature_names"]}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
