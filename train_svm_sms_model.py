from pathlib import Path
import json
import re
import joblib
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sms_evaluation import frame_fingerprint, normalize_text as normalize_text_value, template_key

BASE = Path(__file__).parent
DATA_DIR = BASE / "dataset"
OUTPUT_PATH = BASE / "sms_svm_model.pkl"
METADATA_PATH = BASE / "sms_svm_model_meta.json"
RANDOM_STATE = 42


def normalize_text(series):
    return (
        series.fillna("")
        .astype(str)
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def load_reserved_evaluation_sets():
    """Load fixed test sets and return all template keys reserved from training."""
    india_path = DATA_DIR / "India_SMS_eval_holdout.csv"
    language_path = DATA_DIR / "Indian_SMS_language_eval.csv"
    for path in (india_path, language_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Evaluation set not found: {path}. Run build_sms_evaluation_sets.py first."
            )

    india_eval = pd.read_csv(india_path, encoding="utf-8-sig", dtype=str)
    if not {"text", "label"}.issubset(india_eval.columns):
        raise ValueError(f"Unexpected columns in {india_path.name}.")
    india_eval["text"] = india_eval["text"].fillna("").astype(str).str.strip()
    india_eval["label"] = india_eval["label"].fillna("").astype(str).str.strip().str.lower()
    india_eval = india_eval[
        india_eval["text"].ne("") & india_eval["label"].isin(["ham", "spam"])
    ].copy()
    india_eval["_template"] = india_eval["text"].map(template_key)

    language_eval = pd.read_csv(language_path, encoding="utf-8-sig", dtype=str)
    if not {"text", "label", "language"}.issubset(language_eval.columns):
        raise ValueError(f"Unexpected columns in {language_path.name}.")
    language_eval["text"] = language_eval["text"].fillna("").astype(str).str.strip()
    language_eval["label"] = language_eval["label"].fillna("").astype(str).str.strip().str.lower()
    language_eval["language"] = language_eval["language"].fillna("Unknown").astype(str)
    language_eval = language_eval[
        language_eval["text"].ne("") & language_eval["label"].isin(["ham", "spam"])
    ].copy()
    language_eval["_template"] = language_eval["text"].map(template_key)

    reserved = set(india_eval["_template"]) | set(language_eval["_template"])
    return india_eval, language_eval, reserved


def print_spam_metrics(title, y_true, y_pred):
    print(f"\n=== {title} ===")
    print("Accuracy:", round(accuracy_score(y_true, y_pred) * 100, 2), "%")
    print("Ham precision:", round(precision_score(y_true, y_pred, pos_label="ham", zero_division=0) * 100, 2), "%")
    print("Ham recall:", round(recall_score(y_true, y_pred, pos_label="ham", zero_division=0) * 100, 2), "%")
    print("Spam precision:", round(precision_score(y_true, y_pred, pos_label="spam", zero_division=0) * 100, 2), "%")
    print("Spam recall:", round(recall_score(y_true, y_pred, pos_label="spam", zero_division=0) * 100, 2), "%")
    matrix = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    ham_total = int(matrix[0].sum())
    spam_total = int(matrix[1].sum())
    print("False-positive rate on genuine messages:", round(matrix[0, 1] / ham_total * 100, 2) if ham_total else 0, "%")
    print("False-negative rate on spam messages:", round(matrix[1, 0] / spam_total * 100, 2) if spam_total else 0, "%")
    print("Confusion matrix (rows=true, columns=predicted; order ham, spam):")
    print(matrix)


def load_core_data(reserved_template_keys):
    india_path = DATA_DIR / "India_SMS.csv"
    combined_path = DATA_DIR / "SMS_Combined.csv"
    supplement_path = DATA_DIR / "India_SMS_supplement.csv"

    for path in (india_path, combined_path, supplement_path):
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")

    # India-specific dataset: labels are ham/spam.
    india = pd.read_csv(india_path, encoding="utf-8-sig")
    if not {"text", "label"}.issubset(india.columns):
        raise ValueError(
            f"Unexpected columns in {india_path.name}: {india.columns.tolist()}"
        )
    india = india[["text", "label"]].copy()
    india["text"] = india["text"].fillna("").astype(str).str.strip()
    india["label"] = india["label"].fillna("").astype(str).str.strip().str.lower()
    india = india[
        india["text"].ne("") & india["label"].isin(["ham", "spam"])
    ].copy()
    india["_template"] = india["text"].map(template_key)
    india = india[~india["_template"].isin(reserved_template_keys)].copy()

    # Combined dataset: only explicit binary spam labels are used here.
    combined = pd.read_csv(combined_path, encoding="utf-8-sig")
    if not {"message", "spam label"}.issubset(combined.columns):
        raise ValueError(
            f"Unexpected columns in {combined_path.name}: {combined.columns.tolist()}"
        )
    combined = combined[["message", "spam label"]].copy()
    combined.columns = ["text", "label"]
    combined["text"] = combined["text"].fillna("").astype(str).str.strip()
    combined["label"] = pd.to_numeric(combined["label"], errors="coerce")
    combined = combined[
        combined["text"].ne("") & combined["label"].isin([0, 1])
    ].copy()
    combined["_template"] = combined["text"].map(template_key)
    combined = combined[~combined["_template"].isin(reserved_template_keys)].copy()
    combined["label"] = combined["label"].map({0: "ham", 1: "spam"})

    data = pd.concat([india, combined], ignore_index=True)
    data["_key"] = normalize_text(data["text"])
    data = data[data["_key"].ne("")].copy()

    # Remove exact duplicate texts that carry contradictory labels.
    label_counts = data.groupby("_key")["label"].nunique()
    conflicts = set(label_counts[label_counts > 1].index)
    print("Conflicting message-text groups removed:", len(conflicts))
    data = data[~data["_key"].isin(conflicts)].copy()
    data = data.drop_duplicates(subset="_key").copy()

    return data, supplement_path


def add_training_only_examples(
    X_train, y_train, data_keys, reserved_template_keys, supplement_path
):
    supplement = pd.read_csv(supplement_path, encoding="utf-8-sig")
    if not {"text", "label"}.issubset(supplement.columns):
        raise ValueError(
            f"Unexpected columns in {supplement_path.name}: {supplement.columns.tolist()}"
        )

    supplement = supplement[["text", "label"]].copy()
    supplement["text"] = supplement["text"].fillna("").astype(str).str.strip()
    supplement["label"] = (
        supplement["label"].fillna("").astype(str).str.strip().str.lower()
    )
    supplement = supplement[
        supplement["text"].ne("") & supplement["label"].isin(["ham", "spam"])
    ].copy()
    supplement["_key"] = normalize_text(supplement["text"])
    supplement["_template"] = supplement["text"].map(template_key)
    supplement = supplement[
        ~supplement["_template"].isin(reserved_template_keys)
    ].copy()

    supp_counts = supplement.groupby("_key")["label"].nunique()
    supp_conflicts = set(supp_counts[supp_counts > 1].index)
    supplement = supplement[~supplement["_key"].isin(supp_conflicts)].copy()
    supplement = supplement.drop_duplicates(subset="_key").copy()

    # Do not add duplicate messages that already belong to the core dataset.
    supplement = supplement[~supplement["_key"].isin(data_keys)].copy()

    X_aug = pd.concat(
        [X_train.reset_index(drop=True), supplement["text"].reset_index(drop=True)],
        ignore_index=True,
    )
    y_aug = pd.concat(
        [y_train.reset_index(drop=True), supplement["label"].reset_index(drop=True)],
        ignore_index=True,
    )
    return X_aug, y_aug, len(supplement), len(supp_conflicts)


def load_manual_training_feedback(data, reserved_template_keys):
    """Apply reviewed labels to training only; keep them out of held-out tests."""
    review_path = BASE / "manual_label_review.csv"
    if not review_path.exists():
        return data, pd.DataFrame(columns=["text", "label"]), 0, 0

    review = pd.read_csv(review_path, encoding="utf-8-sig", dtype=str)
    if not {"message", "human_label"}.issubset(review.columns):
        raise ValueError(
            "manual_label_review.csv must contain message and human_label columns."
        )

    review = review[["message", "human_label"]].copy()
    review["message"] = review["message"].fillna("").astype(str).str.strip()
    review["human_label"] = (
        review["human_label"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"0.0": "0", "1.0": "1"})
    )
    review = review[
        review["message"].ne("") & review["human_label"].isin(["0", "1"])
    ].copy()
    review["_template"] = review["message"].map(template_key)
    review = review[~review["_template"].isin(reserved_template_keys)].copy()
    review["_key"] = normalize_text(review["message"])

    label_counts = review.groupby("_key")["human_label"].nunique()
    conflicts = set(label_counts[label_counts > 1].index)
    review = review[~review["_key"].isin(conflicts)].drop_duplicates("_key")
    label_map = dict(zip(review["_key"], review["human_label"].astype(int)))

    data = data.copy()
    data["_manual_label"] = data["_key"].map(label_map)
    reviewed_core = data[data["_manual_label"].notna()][["text", "_manual_label"]].copy()
    reviewed_core["label"] = reviewed_core.pop("_manual_label").map({0: "ham", 1: "spam"})

    unreviewed_core = data[data["_manual_label"].isna()].drop(
        columns=["_manual_label"]
    ).copy()

    core_keys = set(data["_key"])
    unmatched = review[~review["_key"].isin(core_keys)][["message", "human_label"]].copy()
    unmatched.columns = ["text", "label"]
    unmatched["label"] = unmatched["label"].astype(int).map({0: "ham", 1: "spam"})

    manual_training = pd.concat(
        [reviewed_core[["text", "label"]], unmatched], ignore_index=True
    )
    return unreviewed_core, manual_training, len(reviewed_core), len(unmatched)


def load_curated_indian_examples(core_keys, reserved_template_keys):
    """Load curated training messages and the fixed Hindi/Hinglish starter holdout."""
    path = DATA_DIR / "Indian_SMS_reviewed.csv"
    holdout_path = DATA_DIR / "Indian_SMS_language_eval.csv"
    if not path.exists():
        empty = pd.DataFrame(columns=["text", "label", "language"])
        return empty, empty, 0
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"Evaluation set not found: {holdout_path}. Run build_sms_evaluation_sets.py first."
        )

    curated = pd.read_csv(path, encoding="utf-8-sig")
    if not {"text", "label", "language"}.issubset(curated.columns):
        raise ValueError(
            f"Unexpected columns in {path.name}: {curated.columns.tolist()}"
        )
    curated = curated[["text", "label", "language"]].copy()
    curated["text"] = curated["text"].fillna("").astype(str).str.strip()
    curated["label"] = curated["label"].fillna("").astype(str).str.strip().str.lower()
    curated = curated[
        curated["text"].ne("") & curated["label"].isin(["ham", "spam"])
    ].copy()
    curated["_key"] = normalize_text(curated["text"])
    curated["_template"] = curated["text"].map(template_key)
    curated = curated[
        ~curated["_key"].isin(core_keys)
        & ~curated["_template"].isin(reserved_template_keys)
    ].drop_duplicates("_key")

    curated_test = pd.read_csv(holdout_path, encoding="utf-8-sig", dtype=str)
    curated_test["text"] = curated_test["text"].fillna("").astype(str).str.strip()
    curated_test["label"] = curated_test["label"].fillna("").astype(str).str.strip().str.lower()
    curated_test["language"] = curated_test["language"].fillna("Unknown").astype(str)
    curated_test = curated_test[
        curated_test["text"].ne("") & curated_test["label"].isin(["ham", "spam"])
    ].copy()

    # Fail closed if the benchmark examples no longer correspond to the reviewed
    # source labels. Their labels must remain fixed and must never enter training.
    source_curated = pd.read_csv(path, encoding="utf-8-sig")
    source_keys = source_curated["text"].fillna("").astype(str).map(normalize_text_value)
    source_labels = dict(zip(
        source_keys,
        source_curated["label"].fillna("").astype(str).str.strip().str.lower(),
    ))
    if any(source_labels.get(normalize_text_value(row.text)) != row.label for row in curated_test.itertuples()):
        raise ValueError("Hindi/Hinglish evaluation labels no longer match the reviewed source file.")

    return (
        curated[["text", "label"]].reset_index(drop=True),
        curated_test[["text", "label", "language"]].reset_index(drop=True),
        len(curated),
    )


def make_features():
    return FeatureUnion([
        (
            "word_features",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=30000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "character_features",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                max_features=30000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
    ])


def score_map(model, text):
    probabilities = model.predict_proba([text])[0]
    return {
        str(label): round(float(prob) * 100, 2)
        for label, prob in zip(model.classes_, probabilities)
    }


def main():
    india_eval, _, reserved_template_keys = load_reserved_evaluation_sets()
    data, supplement_path = load_core_data(reserved_template_keys)
    all_core_keys = set(data["_key"])

    print("\nCleaned core dataset size:", len(data))
    print("Core class distribution:")
    print(data["label"].value_counts().to_string())

    # Human-reviewed examples correct known source-label errors and are never
    # used to score the held-out test set.
    data, manual_training, reviewed_core_count, unmatched_review_count = (
        load_manual_training_feedback(data, reserved_template_keys)
    )
    curated_training, curated_language_test, curated_count = (
        load_curated_indian_examples(all_core_keys, reserved_template_keys)
    )
    print("\nReviewed core messages added to training:", reviewed_core_count)
    print("Reviewed new messages added to training:", unmatched_review_count)
    print("Curated Hindi/Hinglish messages added to training:", curated_count)

    if data["label"].nunique() != 2 or data["label"].value_counts().min() < 2:
        raise ValueError("Both ham and spam classes need at least two examples.")

    # Hold out core examples before adding synthetic/supplementary records.
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"],
        data["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=data["label"],
    )

    if not manual_training.empty:
        X_train = pd.concat(
            [X_train.reset_index(drop=True), manual_training["text"]],
            ignore_index=True,
        )
        y_train = pd.concat(
            [y_train.reset_index(drop=True), manual_training["label"]],
            ignore_index=True,
        )
    if not curated_training.empty:
        X_train = pd.concat(
            [X_train.reset_index(drop=True), curated_training["text"]],
            ignore_index=True,
        )
        y_train = pd.concat(
            [y_train.reset_index(drop=True), curated_training["label"]],
            ignore_index=True,
        )

    X_train, y_train, n_added, n_conflicts = add_training_only_examples(
        X_train,
        y_train,
        all_core_keys,
        reserved_template_keys,
        supplement_path,
    )

    print("\nSupplementary training messages added:", n_added)
    print("Supplementary conflicting-text groups removed:", n_conflicts)
    print("Training size including supplement:", len(X_train))
    print("Held-out core test size:", len(X_test))
    print("\nTraining alternative algorithm: calibrated Linear SVM")

    # CalibratedClassifierCV provides probability-like scores for the UI.
    # These are model scores, not guaranteed real-world fraud probabilities.
    base_pipeline = Pipeline([
        ("features", make_features()),
        ("classifier", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
    ])
    model = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=3,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== HELD-OUT EVALUATION ===")
    print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
    print("Ham precision:", round(precision_score(y_test, y_pred, pos_label="ham") * 100, 2), "%")
    print("Ham recall:", round(recall_score(y_test, y_pred, pos_label="ham") * 100, 2), "%")
    print("Spam precision:", round(precision_score(y_test, y_pred, pos_label="spam") * 100, 2), "%")
    print("Spam recall:", round(recall_score(y_test, y_pred, pos_label="spam") * 100, 2), "%")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["Not Spam (ham)", "Spam"],
        zero_division=0,
    ))
    print("Confusion matrix (rows=true, columns=predicted; order ham, spam):")
    print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))

    if not curated_language_test.empty:
        language_pred = model.predict(curated_language_test["text"])
        print_spam_metrics(
            "FIXED HINDI/HINGLISH STARTER HOLDOUT (small curated QA set)",
            curated_language_test["label"],
            language_pred,
        )
        print(classification_report(
            curated_language_test["label"],
            language_pred,
            labels=["ham", "spam"],
            target_names=["Not Spam (ham)", "Spam"],
            zero_division=0,
        ))
        language_results = curated_language_test.copy()
        language_results["predicted"] = language_pred
        for language, subset in language_results.groupby("language"):
            print(
                f"Language/category slice {language}: "
                f"{len(subset)} examples; gold labels "
                f"{subset['label'].value_counts().sort_index().to_dict()}; "
                "not enough mixed-label examples for a language accuracy claim."
            )

    india_eval_pred = model.predict(india_eval["text"])
    print_spam_metrics(
        "FIXED INDIA SMS HOLDOUT (template-grouped; excluded from training)",
        india_eval["label"],
        india_eval_pred,
    )

    # A small diagnostic set: these examples are NOT used for training.
    diagnostics = [
        (
            "Personal SMS",
            "Hi, I will reach college in 10 minutes.",
        ),
        (
            "University conference announcement",
            "ONLY FOR LADIES. Very good afternoon to all. The department of "
            "commerce is organizing an international conference starting "
            "from 23 and ending on 25 Oct 2026. We need 2 female volunteers "
            "to handle on-campus management. Volunteers will receive meals "
            "and a certificate. Please note the conference timing is 9:00 am "
            "to 9:00 pm.",
        ),
        (
            "University Cultural Council notice",
            "Kindly share the list of identified students with the Cultural "
            "Council by 10 October 2026. With regards, Director, Cultural "
            "Council, Central University of Haryana.",
        ),
        (
            "Government exam notice",
            "Kindly visit https://ssc.gov.in/ for downloading your JEE-2026 "
            "Admit Card, scheduled to be held on 03-11-2026. SSC",
        ),
        (
            "Courier pickup handover",
            "Order Update: Please give the Pickup code XXXX for order ORDERID "
            "to the partner ONLY when they are at the doorstep - Shadowfax",
        ),
        (
            "Luminous service closure",
            "Dear Customer, your Luminous service request XXXXXXXXXX has been "
            "completed. Please share the closure code: XXXXXX with our service "
            "expert for updation. This code is valid for 10 minutes.",
        ),
        (
            "Structured bank transaction",
            "Your Ac Xx2212 debited Rs.500.00 for transfer to Vineet "
            "Ac Xx2584 at 17.10.26. If not done by you, call "
            "1800111109. YONO SBI",
        ),
        (
            "Suspicious fake bank alert",
            "YONO SBI ALERT: Your account will be blocked today. Verify "
            "your details at https://sbi-security.example.invalid and "
            "enter your UPI PIN.",
        ),
        (
            "Prize scam",
            "Congratulations! You won Rs 50000. Pay a processing fee "
            "to claim your prize immediately.",
        ),
    ]

    print("\n=== DIAGNOSTICS (not a test-set accuracy measure) ===")
    for title, text in diagnostics:
        pred = str(model.predict([text])[0])
        print(f"\n{title}")
        print("Prediction:", pred)
        print("Scores:", score_map(model, text))
    # Save the selected general SMS model used by the apps.
    joblib.dump(model, OUTPUT_PATH)
    metadata = {
        "model_file": OUTPUT_PATH.name,
        "india_holdout_sha256": frame_fingerprint(india_eval, "text", "label"),
        "language_holdout_sha256": frame_fingerprint(
            curated_language_test, "text", "label"
        ) if not curated_language_test.empty else None,
        "india_holdout_rows": int(len(india_eval)),
        "language_holdout_rows": int(len(curated_language_test)),
        "holdout_template_groups_excluded_from_training": int(len(reserved_template_keys)),
        "score_note": "Model scores are not calibrated fraud probabilities.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSelected SMS model saved as: {OUTPUT_PATH.name}")
    print(f"Evaluation metadata saved as: {METADATA_PATH.name}")


if __name__ == "__main__":
    main()
