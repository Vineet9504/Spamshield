"""Create fixed Indian SMS holdouts grouped by message template.

The resulting CSVs are reserved for evaluation and must stay out of training.
The main holdout is selected from India_SMS.csv. The small Hindi/Hinglish set is
kept separate because it is a curated starter set, not a representative sample.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from sms_evaluation import case_id, template_key


BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset"
INDIA_SOURCE = DATA_DIR / "India_SMS.csv"
INDIA_HOLDOUT = DATA_DIR / "India_SMS_eval_holdout.csv"
LANGUAGE_SOURCE = DATA_DIR / "Indian_SMS_reviewed.csv"
LANGUAGE_HOLDOUT = DATA_DIR / "Indian_SMS_language_eval.csv"


def load_clean_india_source() -> pd.DataFrame:
    data = pd.read_csv(INDIA_SOURCE, encoding="utf-8-sig", dtype=str)
    data.columns = data.columns.str.strip()
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("India_SMS.csv must contain text and label columns.")

    data = data[["text", "label"]].copy()
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["label"] = data["label"].fillna("").astype(str).str.strip().str.lower()
    data = data[data["text"].ne("") & data["label"].isin(["ham", "spam"])].copy()
    data["_template"] = data["text"].map(template_key)
    data = data[data["_template"].ne("")].copy()

    conflicts = data.groupby("_template")["label"].nunique()
    conflict_keys = set(conflicts[conflicts > 1].index)
    if conflict_keys:
        raise ValueError(
            f"Resolve {len(conflict_keys)} India SMS template groups with conflicting labels before building the holdout."
        )
    return data.drop_duplicates("_template").reset_index(drop=True)


def make_india_holdout() -> pd.DataFrame:
    source = load_clean_india_source()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _, holdout_indices = next(
        splitter.split(source["text"], source["label"], groups=source["_template"])
    )
    holdout = source.iloc[holdout_indices][["text", "label"]].copy()
    holdout.insert(0, "case_id", holdout["text"].map(case_id))
    holdout.insert(3, "source", "India_SMS.csv")
    return holdout.sort_values("case_id").reset_index(drop=True)


def make_language_holdout() -> pd.DataFrame:
    if not LANGUAGE_SOURCE.exists():
        return pd.DataFrame(columns=["case_id", "text", "label", "smishing_label", "language", "source"])

    data = pd.read_csv(LANGUAGE_SOURCE, encoding="utf-8-sig", dtype=str)
    required = {"text", "label", "language"}
    if not required.issubset(data.columns):
        raise ValueError(
            f"{LANGUAGE_SOURCE.name} must contain text, label, and language columns."
        )
    if "smishing_label" not in data.columns:
        data["smishing_label"] = ""
    if "source" not in data.columns:
        data["source"] = "curated starter examples"

    data = data[["text", "label", "smishing_label", "language", "source"]].copy()
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["label"] = data["label"].fillna("").astype(str).str.strip().str.lower()
    data["language"] = data["language"].fillna("Unknown").astype(str).str.strip()
    data = data[data["text"].ne("") & data["label"].isin(["ham", "spam"])].copy()
    data["_template"] = data["text"].map(template_key)
    data = data.drop_duplicates("_template").reset_index(drop=True)
    data["_stratum"] = data["label"] + "|" + data["language"]

    _, holdout_indices = train_test_split(
        data.index.to_numpy(),
        test_size=0.25,
        random_state=31,
        stratify=data["_stratum"],
    )
    holdout = data.loc[holdout_indices, ["text", "label", "smishing_label", "language", "source"]].copy()
    holdout.insert(0, "case_id", holdout["text"].map(case_id))
    return holdout.sort_values("case_id").reset_index(drop=True)


def main() -> None:
    india_holdout = make_india_holdout()
    language_holdout = make_language_holdout()

    india_holdout.to_csv(INDIA_HOLDOUT, index=False, encoding="utf-8-sig")
    language_holdout.to_csv(LANGUAGE_HOLDOUT, index=False, encoding="utf-8-sig")

    print("Fixed evaluation sets created; message text is not printed.")
    print(f"India holdout: {len(india_holdout)} messages")
    print("India holdout labels:")
    print(india_holdout["label"].value_counts().sort_index().to_string())
    if not language_holdout.empty:
        print(f"\nHindi/Hinglish starter holdout: {len(language_holdout)} messages")
        print("Starter labels by language:")
        print(pd.crosstab(language_holdout["language"], language_holdout["label"]).to_string())
    print(f"\nSaved: {INDIA_HOLDOUT.relative_to(BASE)}")
    print(f"Saved: {LANGUAGE_HOLDOUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
