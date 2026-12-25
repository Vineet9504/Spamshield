
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Step 1: Load the large email dataset
print("Loading email dataset...")

data = pd.read_csv(
    "dataset/df.csv",
    usecols=["label", "text"]
)

print("Original records:", len(data))

# Step 2: Clean missing values
data = data.dropna(subset=["label"]).copy()

data["label"] = pd.to_numeric(
    data["label"], errors="coerce"
)
data = data.dropna(subset=["label"]).copy()
data["label"] = data["label"].astype(int)

data["text"] = data["text"].fillna("").astype(str).str.strip()

# Remove empty messages and duplicate label-text pairs
data = data[data["text"] != ""].copy()
data = data.drop_duplicates(subset=["label", "text"]).copy()

# Check that labels match the expected three categories
valid_labels = {0, 1, 2}

if set(data["label"].unique()) != valid_labels:
    raise ValueError(
        f"Unexpected labels found: {sorted(data['label'].unique())}"
    )

print("Records after cleaning:", len(data))

# Step 3: Display class distribution
label_names = {
    0: "Ham (Normal)",
    1: "Phish",
    2: "Spam"
}

print("\nCLASS DISTRIBUTION:")
print(data["label"].map(label_names).value_counts())

# Step 4: Separate messages and labels
X = data["text"]
y = data["label"]

# Step 5: Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# Step 6: Create the ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=50000,
            min_df=2,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    ("classifier", MultinomialNB(alpha=0.5))
])

# Step 7: Train the model
print("\nTraining model. This may take some time...")
model.fit(X_train, y_train)
print("Training completed!")

# Step 8: Evaluate on unseen test messages
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=["Ham (Normal)", "Phish", "Spam"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("Order: Ham, Phish, Spam")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

# Step 9: Save the new email model separately
joblib.dump(model, "email_spam_model.pkl")

print("\nEmail model saved as email_spam_model.pkl")
