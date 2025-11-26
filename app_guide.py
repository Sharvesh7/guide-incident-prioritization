# app_guide.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path("model") / "guide_incident_grade.joblib"

st.set_page_config(page_title="GUIDE Incident Triage (IncidentGrade)", layout="wide")

@st.cache_resource
def load_artifact(path: Path):
    art = joblib.load(path)
    pipeline = art["pipeline"]
    feature_names = art["feature_names"]
    numeric_features = art["numeric_features"]
    categorical_features = art["categorical_features"]
    label_classes = art["label_encoder_classes"]
    return pipeline, feature_names, numeric_features, categorical_features, label_classes


def build_manual_input(feature_names, numeric_features, categorical_features):
    """
    Build manual input row for the GUIDE feature set.

    We now treat SuspicionLevel as CATEGORICAL (e.g., "Suspicious", "NotSuspicious").
    """
    st.subheader("Manual Incident Features")

    row = {}

    # SuspicionLevel is categorical now
    if "SuspicionLevel" in categorical_features:
        row["SuspicionLevel"] = st.text_input(
            "SuspicionLevel",
            value="Suspicious",
            help="e.g., Suspicious, NotSuspicious, High, Low (use values you see in GUIDE_Train.csv).",
        )

    cat_help = "Free text; use realistic values from dataset if possible (e.g., CommandAndControl, Malware, Phishing, etc.)"

    def cat_input(col_name, placeholder=""):
        # Skip SuspicionLevel since we handled it above
        if col_name == "SuspicionLevel":
            return row["SuspicionLevel"]
        return st.text_input(f"{col_name}", value=placeholder, help=cat_help)

    for col in categorical_features:
        if col == "SuspicionLevel":
            # already handled
            continue
        if col == "Category":
            row[col] = cat_input(col, "CommandAndControl")
        elif col == "ActionGrouped":
            row[col] = cat_input(col, "Allow")
        elif col == "EntityType":
            row[col] = cat_input(col, "Ip")
        elif col == "EvidenceRole":
            row[col] = cat_input(col, "Primary")
        elif col == "ThreatFamily":
            row[col] = cat_input(col, "Unknown")
        elif col == "ResourceType":
            row[col] = cat_input(col, "Device")
        elif col == "Roles":
            row[col] = cat_input(col, "User")
        elif col == "OSFamily":
            row[col] = cat_input(col, "Windows")
        elif col == "AntispamDirection":
            row[col] = cat_input(col, "Inbound")
        elif col == "LastVerdict":
            row[col] = cat_input(col, "NotReviewed")
        elif col == "CountryCode":
            row[col] = cat_input(col, "US")
        else:
            row[col] = cat_input(col, "")

    # numeric_features is currently empty, but we keep code generic
    for col in numeric_features:
        if col not in row:
            row[col] = st.number_input(col, value=0.0)

    # Align columns
    data = {f: row.get(f, "") for f in feature_names}
    df = pd.DataFrame([data])
    return df


def predict_incident_grade(pipeline, X, label_classes):
    """
    Return predicted label and full probability vector.
    """
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X)[0]  # first row
        # proba[i] corresponds to label_classes[i]
        top_idx = int(np.argmax(proba))
        top_label = label_classes[top_idx]
        top_score = float(proba[top_idx])
        return top_label, top_score, proba
    else:
        pred = pipeline.predict(X)[0]
        idx = int(pred)
        return label_classes[idx], 1.0, None


# ---- MAIN APP ----

st.title("Microsoft GUIDE — Incident Triage (IncidentGrade Prediction)")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

pipeline, feature_names, numeric_features, categorical_features, label_classes = load_artifact(MODEL_PATH)

st.sidebar.header("Model Info")
st.sidebar.write("Model path:", str(MODEL_PATH))
st.sidebar.write("Features used:", feature_names)
st.sidebar.write("Numeric features:", numeric_features)
st.sidebar.write("Categorical features:", categorical_features)
st.sidebar.write("Label classes (IncidentGrade):", label_classes)

# --- Manual input scoring ---
st.header("Manual Incident Scoring")

with st.form("manual_form"):
    df_manual = build_manual_input(feature_names, numeric_features, categorical_features)
    submitted = st.form_submit_button("Score this incident")

if submitted:
    st.write("### Aligned manual row")
    st.write(df_manual)

    try:
        label, score, proba = predict_incident_grade(pipeline, df_manual, label_classes)
        st.success(f"Predicted IncidentGrade: **{label}** (confidence: {score:.4f})")

        # Map grade to intuitive priority
        label_lower = str(label).lower()
        if "true" in label_lower and "positive" in label_lower:
            priority = "HIGH"
        elif "benign" in label_lower:
            priority = "MEDIUM"
        elif "false" in label_lower:
            priority = "LOW"
        else:
            priority = "UNKNOWN"

        st.write("Mapped priority (for SOC triage):", priority)

        if proba is not None:
            st.write("Full probability vector (per IncidentGrade):")
            prob_df = pd.DataFrame(
                {"IncidentGrade": label_classes, "Probability": proba}
            )
            st.dataframe(prob_df)
    except Exception as e:
        st.error("Scoring failed: " + str(e))

st.markdown("---")
st.header("Batch scoring from CSV (GUIDE-style features)")

uploaded = st.file_uploader(
    "Upload CSV with at least some of these columns", type=["csv"]
)

if uploaded is not None:
    try:
        df_upload = pd.read_csv(uploaded)
        st.write("Uploaded shape:", df_upload.shape)
        st.write("Uploaded columns:", df_upload.columns.tolist())

        # Align columns: missing -> default; extra columns ignored
        aligned = pd.DataFrame()
        for f in feature_names:
            if f in df_upload.columns:
                aligned[f] = df_upload[f]
            else:
                # default numeric = 0, default categorical = "missing"
                if f in numeric_features:
                    aligned[f] = 0.0
                else:
                    aligned[f] = "missing"

        st.write("Aligned head:")
        st.write(aligned.head())

        labels = []
        scores = []

        if hasattr(pipeline, "predict_proba"):
            proba_all = pipeline.predict_proba(aligned)
            for i in range(len(aligned)):
                p = proba_all[i]
                idx = int(np.argmax(p))
                labels.append(label_classes[idx])
                scores.append(float(p[idx]))
        else:
            preds = pipeline.predict(aligned)
            for p in preds:
                idx = int(p)
                labels.append(label_classes[idx])
                scores.append(1.0)

        out = df_upload.copy()
        out["_IncidentGrade_pred"] = labels
        out["_score"] = scores

        # Add triage priority mapping
        def map_priority(lbl):
            lbl_low = str(lbl).lower()
            if "true" in lbl_low and "positive" in lbl_low:
                return "HIGH"
            elif "benign" in lbl_low:
                return "MEDIUM"
            elif "false" in lbl_low:
                return "LOW"
            return "UNKNOWN"

        out["_priority"] = out["_IncidentGrade_pred"].apply(map_priority)

        st.write("Scored sample (first 20 rows):")
        st.write(out.head(20))

        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download scored CSV", csv_bytes, "guide_scored_incidents.csv")

    except Exception as e:
        st.error("Failed to score uploaded CSV: " + str(e))
