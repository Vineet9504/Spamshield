
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

BASE = Path(__file__).parent
DATA_PATH = BASE / "dataset" / "SMS_Combined.csv"
OUTPUT_PATH = BASE / "sms_smishing_model.pkl"

print("Loading combined SMS dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
df.columns = df.columns.str.strip()

required = {"message", "smishing label"}
missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Required columns are missing: {sorted(missing)}. "
        f"Available columns: {df.columns.tolist()}"
    )

df = df[["message", "smishing label"]].copy()
df.columns = ["text", "label"]

df["text"] = df["text"].fillna("").astype(str).str.strip()
df["label"] = pd.to_numeric(df["label"], errors="coerce")

# Use only rows with explicit binary smishing labels.
df = df[
    df["text"].ne("") &
    df["label"].isin([0, 1])
].copy()

df["label"] = df["label"].astype(int)

# Normalize exact duplicate text to prevent duplicate leakage
# and remove identical text assigned conflicting labels.
df["_key"] = (
    df["text"]
    .str.casefold()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

label_counts = df.groupby("_key")["label"].nunique()
conflicting_keys = set(label_counts[label_counts > 1].index)

print("Conflicting text groups removed:", len(conflicting_keys))

df = df[~df["_key"].isin(conflicting_keys)].copy()
df = df.drop_duplicates(subset="_key").copy()

# Feed explicitly reviewed examples into training for the smishing model too.
# Reviewed records are removed from the held-out set to prevent leakage.
review_path = BASE / "manual_label_review.csv"
manual_training = pd.DataFrame(columns=["text", "label"])
reviewed_count = 0
unmatched_count = 0
all_core_keys = set(df["_key"])

if review_path.exists():
    review = pd.read_csv(review_path, encoding="utf-8-sig", dtype=str)
    if "human_smishing_label" in review.columns:
        review = review[["message", "human_smishing_label"]].copy()
        review["message"] = review["message"].fillna("").astype(str).str.strip()
        review["human_smishing_label"] = (
            review["human_smishing_label"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"0.0": "0", "1.0": "1"})
        )
        review = review[
            review["message"].ne("")
            & review["human_smishing_label"].isin(["0", "1"])
        ].copy()
        review["_key"] = (
            review["message"].str.casefold()
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        review_conflicts = review.groupby("_key")[
            "human_smishing_label"
        ].nunique()
        if (review_conflicts > 1).any():
            raise ValueError(
                "Manual smishing feedback has conflicting labels for identical messages."
            )
        review = review.drop_duplicates(subset="_key")
        review_labels = dict(
            zip(review["_key"], review["human_smishing_label"].astype(int))
        )

        df["_manual_label"] = df["_key"].map(review_labels)
        reviewed_core = df[df["_manual_label"].notna()][["text", "_manual_label"]].copy()
        reviewed_core["label"] = reviewed_core.pop("_manual_label").astype(int)
        unreviewed = df[df["_manual_label"].isna()].drop(
            columns=["_manual_label"]
        ).copy()

        unmatched = review[~review["_key"].isin(all_core_keys)][
            ["message", "human_smishing_label"]
        ].copy()
        unmatched.columns = ["text", "label"]
        unmatched["label"] = unmatched["label"].astype(int)
        manual_training = pd.concat(
            [reviewed_core[["text", "label"]], unmatched], ignore_index=True
        )
        reviewed_count = len(reviewed_core)
        unmatched_count = len(unmatched)
        df = unreviewed

print("Reviewed core smishing examples added to training:", reviewed_count)
print("New reviewed smishing examples added to training:", unmatched_count)

print("\nCleaned dataset size:", len(df))
print("\nSmishing label distribution:")
print(df["label"].value_counts().sort_index())

if df["label"].nunique() != 2:
    raise ValueError("Both smishing labels 0 and 1 are required.")

if df["label"].value_counts().min() < 2:
    raise ValueError("Not enough messages in one class.")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.20,
    random_state=42,
    stratify=df["label"],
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

curated_path = BASE / "dataset" / "Indian_SMS_reviewed.csv"
curated_count = 0
curated_language_test = pd.DataFrame(columns=["text", "smishing_label"])
if curated_path.exists():
    curated = pd.read_csv(curated_path, encoding="utf-8-sig")
    if not {"text", "smishing_label", "language"}.issubset(curated.columns):
        raise ValueError(
            f"Unexpected columns in {curated_path.name}: {curated.columns.tolist()}"
        )
    curated = curated[["text", "smishing_label", "language"]].copy()
    curated["text"] = curated["text"].fillna("").astype(str).str.strip()
    curated["smishing_label"] = pd.to_numeric(
        curated["smishing_label"], errors="coerce"
    )
    curated = curated[
        curated["text"].ne("") & curated["smishing_label"].isin([0, 1])
    ].copy()
    curated["_key"] = (
        curated["text"].str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    )
    curated = curated[~curated["_key"].isin(all_core_keys)].drop_duplicates("_key")
    curated["_stratum"] = (
        curated["smishing_label"].astype(str) + "|" + curated["language"].astype(str)
    )
    curated_train, curated_language_test = train_test_split(
        curated,
        test_size=0.25,
        random_state=31,
        stratify=curated["_stratum"],
    )
    curated_count = len(curated_train)
    X_train = pd.concat(
        [X_train.reset_index(drop=True), curated_train["text"]], ignore_index=True
    )
    y_train = pd.concat(
        [y_train.reset_index(drop=True), curated_train["smishing_label"].astype(int)],
        ignore_index=True,
    )

print("Curated Hindi/Hinglish examples added to smishing training:", curated_count)

features = FeatureUnion([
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

model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(max_iter=2000)),
])

print("\nTraining separate smishing risk model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(
    "\nHeld-out test accuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%",
)

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Not Smishing (0)", "Smishing (1)"],
    zero_division=0,
))

print("\nConfusion matrix (rows=true, columns=predicted)")
print("Order: Not Smishing, Smishing")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

if not curated_language_test.empty:
    language_pred = model.predict(curated_language_test["text"])
    print("\n=== HELD-OUT HINDI/HINGLISH STARTER SET ===")
    print("Accuracy:", round(accuracy_score(
        curated_language_test["smishing_label"], language_pred
    ) * 100, 2), "%")
    print(classification_report(
        curated_language_test["smishing_label"],
        language_pred,
        labels=[0, 1],
        target_names=["Not Smishing", "Smishing"],
        zero_division=0,
    ))

# Save separately; do not overwrite the general SMS model.
joblib.dump(model, OUTPUT_PATH)
print(f"\nModel saved as: {OUTPUT_PATH.name}")

# Diagnostic examples only; their outputs are NOT accuracy measurements.
diagnostic_messages = [
    (
        "Ordinary personal message",
        "Hi, I will reach college in 10 minutes.",
    ),
    (
        "Bank transaction alert",
        "Your Ac Xx2212 debited Rs.500.00 for transfer to Vineet "
        "Ac Xx2584 at 17.10.26. If not done by you, call "
        "1800111109. YONO SBI",
    ),
    (
        "Suspicious bank impersonation",
        "YONO SBI ALERT: Your account will be blocked today. "
        "Verify your details at https://sbi-security.example.invalid "
        "and enter your UPI PIN.",
    ),
    (
        "Credential-harvesting message",
        "Your bank reward is waiting. Share your OTP and password "
        "to claim your prize immediately.",
    ),
]

print("\nDiagnostic predictions (not a test set):")

for name, message in diagnostic_messages:
    predicted_label = int(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]
    classes = model.classes_

    scores = {
        int(label): round(float(score) * 100, 2)
        for label, score in zip(classes, probabilities)
    }

    print(f"\n{name}")
    print("Predicted label:", predicted_label)
    print("Scores:", scores)

print("\nTraining and diagnostic run complete.")
