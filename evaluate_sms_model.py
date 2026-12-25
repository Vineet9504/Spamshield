"""Evaluate the saved SMS model on fixed, template-isolated holdout sets.

Only aggregate metrics and opaque case IDs are written to the report files;
raw message text is never included in terminal output or prediction exports.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from sms_evaluation import case_id, frame_fingerprint


BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset"
MODEL_PATH = BASE / "sms_svm_model.pkl"
METADATA_PATH = BASE / "sms_svm_model_meta.json"
METRICS_PATH = BASE / "sms_model_eval_metrics.json"
PREDICTIONS_PATH = BASE / "sms_model_eval_predictions.csv"


def load_eval(path: Path, required: set[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    if not required.issubset(frame.columns):
        raise ValueError(f"{path.name} is missing required columns: {sorted(required - set(frame.columns))}")
    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame["label"] = frame["label"].fillna("").astype(str).str.strip().str.lower()
    frame = frame[frame["text"].ne("") & frame["label"].isin(["ham", "spam"])].copy()
    if "case_id" not in frame.columns:
        frame["case_id"] = frame["text"].map(case_id)
    return frame.reset_index(drop=True)


def summarize(y_true, y_pred) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    ham_total = int(matrix[0].sum())
    spam_total = int(matrix[1].sum())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=["ham", "spam"], zero_division=0
    )
    return {
        "rows": int(len(y_true)),
        "class_counts": {
            "ham": int((pd.Series(y_true) == "ham").sum()),
            "spam": int((pd.Series(y_true) == "spam").sum()),
        },
        "accuracy_percent": round(float(accuracy_score(y_true, y_pred) * 100), 2),
        "ham_precision_percent": round(float(precision[0] * 100), 2),
        "ham_recall_percent": round(float(recall[0] * 100), 2),
        "spam_precision_percent": round(float(precision[1] * 100), 2),
        "spam_recall_percent": round(float(recall[1] * 100), 2),
        "ham_false_positive_rate_percent": round(float(matrix[0, 1] / ham_total * 100), 2) if ham_total else None,
        "spam_false_negative_rate_percent": round(float(matrix[1, 0] / spam_total * 100), 2) if spam_total else None,
        "confusion_matrix_true_rows_predicted_columns_ham_spam": matrix.tolist(),
        "per_class_f1": {
            "ham": round(float(f1[0]), 4),
            "spam": round(float(f1[1]), 4),
        },
    }


def score_rows(model, frame: pd.DataFrame, split_name: str) -> tuple[dict, list[dict]]:
    y_pred = model.predict(frame["text"])
    summary = summarize(frame["label"].tolist(), y_pred.tolist())
    probabilities = None
    if hasattr(model, "predict_proba"):
        class_names = [str(value) for value in model.classes_]
        if "spam" in class_names:
            probabilities = model.predict_proba(frame["text"])[:, class_names.index("spam")]

    records = []
    for position, (_, row) in enumerate(frame.iterrows()):
        records.append({
            "case_id": row["case_id"],
            "split": split_name,
            "language": row.get("language", "unspecified"),
            "actual": row["label"],
            "predicted": str(y_pred[position]),
            "spam_model_score_percent": round(float(probabilities[position] * 100), 2) if probabilities is not None else None,
        })
    return summary, records


def main() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Train the model with train_svm_sms_model.py first; a model metadata stamp is required to prevent evaluating a model that saw the holdout."
        )

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("model_file") != MODEL_PATH.name:
        raise ValueError("The metadata stamp does not match the SMS model file.")

    india = load_eval(DATA_DIR / "India_SMS_eval_holdout.csv", {"text", "label"})
    language = load_eval(
        DATA_DIR / "Indian_SMS_language_eval.csv", {"text", "label", "language"}
    )
    if frame_fingerprint(india, "text", "label") != metadata.get("india_holdout_sha256"):
        raise ValueError("India SMS holdout changed since training; refusing to report a stale comparison.")
    if frame_fingerprint(language, "text", "label") != metadata.get("language_holdout_sha256"):
        raise ValueError("Hindi/Hinglish holdout changed since training; refusing to report a stale comparison.")

    model = joblib.load(MODEL_PATH)
    india_summary, predictions = score_rows(model, india, "india_sms_holdout")
    language_summary, language_predictions = score_rows(model, language, "hindi_hinglish_starter")
    predictions.extend(language_predictions)

    language_slices = {}
    for name, subset in language.groupby("language"):
        y_pred = model.predict(subset["text"])
        label_counts = subset["label"].value_counts().to_dict()
        has_both_labels = set(label_counts) == {"ham", "spam"}
        slice_report = {
            "rows": int(len(subset)),
            "gold_label_counts": {key: int(value) for key, value in label_counts.items()},
            "both_labels_present": has_both_labels,
        }
        if has_both_labels:
            slice_report["metrics"] = summarize(subset["label"].tolist(), y_pred.tolist())
        else:
            slice_report["accuracy_percent_descriptive_only"] = round(
                float(accuracy_score(subset["label"], y_pred) * 100), 2
            )
            slice_report["note"] = "Single-label slice; do not interpret as language performance."
        language_slices[str(name)] = slice_report

    report = {
        "model_file": MODEL_PATH.name,
        "evaluation_note": "Scores measure these fixed held-out datasets only; they do not guarantee real-world safety or fraud probability.",
        "india_sms_template_grouped_holdout": india_summary,
        "hindi_hinglish_curated_starter_holdout": {
            **language_summary,
            "caveat": "Very small curated starter set; not a representative Hindi/Hinglish performance estimate.",
            "by_language": language_slices,
        },
    }

    METRICS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(predictions).to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    print("Evaluation complete. No message text was printed or exported.")
    print("India SMS holdout:", india_summary["rows"], "messages")
    print("  Accuracy:", india_summary["accuracy_percent"], "%")
    print("  Genuine-message false-positive rate:", india_summary["ham_false_positive_rate_percent"], "%")
    print("Hindi/Hinglish starter holdout:", language_summary["rows"], "messages (small QA set)")
    print("  Accuracy:", language_summary["accuracy_percent"], "%")
    print("Metrics:", METRICS_PATH.name)
    print("Opaque case predictions:", PREDICTIONS_PATH.name)


if __name__ == "__main__":
    main()
