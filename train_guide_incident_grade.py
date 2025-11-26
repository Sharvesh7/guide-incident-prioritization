# train_guide_incident_grade.py
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from xgboost import XGBClassifier

# ---- FEATURE CONFIG ----
# IMPORTANT: SuspicionLevel is TEXT ("Suspicious", "NotSuspicious", etc.) in GUIDE_Train.csv,
# so we treat it as CATEGORICAL, not numeric.

NUMERIC_FEATURES: list[str] = []  # no numeric features for now

CATEGORICAL_FEATURES = [
    "SuspicionLevel",   # moved here from numeric
    "Category",
    "ActionGrouped",
    "EntityType",
    "EvidenceRole",
    "ThreatFamily",
    "ResourceType",
    "Roles",
    "OSFamily",
    "AntispamDirection",
    "LastVerdict",
    "CountryCode",
]

ALL_FEATURES = (NUMERIC_FEATURES + CATEGORICAL_FEATURES)
TARGET_COL = "IncidentGrade"


def load_guide_train(csv_path: Path, sample_rows: int | None = 500_000) -> pd.DataFrame:
    """
    Load GUIDE_Train.csv. Optionally sample to reduce memory.
    """
    print(f"Loading GUIDE training data from: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    print("Full shape:", df.shape)

    # drop rows without IncidentGrade
    if TARGET_COL not in df.columns:
        raise ValueError(f"{TARGET_COL} column not found in {csv_path}")

    df = df.dropna(subset=[TARGET_COL])
    print("After dropping rows with missing IncidentGrade:", df.shape)

    # Optional: sample for speed
    if sample_rows is not None and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=42)
        print(f"Sampled down to {sample_rows} rows")

    return df


def build_pipeline():
    """
    Build a preprocessing + XGBClassifier pipeline for multi-class IncidentGrade.
    """

    # numeric_transformer is defined but used on an empty list for now
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformers = []
    if NUMERIC_FEATURES:
        transformers.append(("num", numeric_transformer, NUMERIC_FEATURES))
    # add categorical (always present)
    transformers.append(("cat", categorical_transformer, CATEGORICAL_FEATURES))

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # XGBoost multi-class classifier
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",  # multi-class
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", clf),
        ]
    )

    return pipe


def main(
    csv_path: str,
    out_model: str,
    test_size: float = 0.2,
    random_state: int = 42,
    sample_rows: int | None = 500_000,
):
    csv_path = Path(csv_path)
    out_model = Path(out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    df = load_guide_train(csv_path, sample_rows=sample_rows)

    # 2. Check all feature columns exist
    missing = [c for c in ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in GUIDE_Train.csv: {missing}")

    X = df[ALL_FEATURES].copy()
    y_raw = df[TARGET_COL].astype(str)

    print("Unique IncidentGrade labels:", sorted(y_raw.unique().tolist()))

    # 3. Encode labels (TP, FP, BP, etc.) -> integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = le.classes_
    print("LabelEncoder classes:", classes)

    # 4. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print("Train size:", X_train.shape, "Test size:", X_test.shape)

    # 5. Build pipeline
    pipe = build_pipeline()

    # 6. Fit model
    print("Fitting XGBoost multi-class model on GUIDE (categorical SuspicionLevel)...")
    pipe.fit(X_train, y_train)

    # 7. Evaluate
    y_pred = pipe.predict(X_test)
    print("\nClassification report (IncidentGrade multi-class):")
    print(
        classification_report(
            y_test, y_pred, target_names=classes, digits=4
        )
    )

    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print("Macro F1:", macro_f1)

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_test, y_pred))

    # 8. Save artifact
    artifact = {
        "pipeline": pipe,
        "feature_names": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "label_encoder_classes": classes.tolist(),
        "target_name": TARGET_COL,
        "label_encoder": le,
        "source_csv": str(csv_path),
    }

    joblib.dump(artifact, out_model)
    print(f"\nSaved GUIDE IncidentGrade model to: {out_model}")

    # 9. Show a few example predictions
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(X_test)
        # top 10 rows by max prob (most confident)
        max_conf = proba.max(axis=1)
        top_idx = np.argsort(-max_conf)[:10]

        print("\nTop 10 most confident predictions (index, true, pred, confidence):")
        for idx in top_idx:
            true_label = classes[y_test[idx]]
            pred_label = classes[y_pred[idx]]
            conf = max_conf[idx]
            print(f"{idx:7d}  true={true_label:15s} pred={pred_label:15s} conf={conf:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train multi-class IncidentGrade classifier on GUIDE_Train.csv"
    )
    parser.add_argument("--csv_path", type=str, default="data/GUIDE_Train.csv")
    parser.add_argument("--out_model", type=str, default="model/guide_incident_grade.joblib")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--sample_rows", type=int, default=500000)

    args = parser.parse_args()

    main(
        csv_path=args.csv_path,
        out_model=args.out_model,
        test_size=args.test_size,
        random_state=args.random_state,
        sample_rows=args.sample_rows,
    )
