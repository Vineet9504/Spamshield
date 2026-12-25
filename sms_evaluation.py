"""Shared helpers for leakage-resistant SMS evaluation splits."""

from __future__ import annotations

import hashlib
import re
import unicodedata

import pandas as pd


def normalize_text(value: object) -> str:
    """Normalize exact message text for duplicate checks."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def template_key(value: object) -> str:
    """Normalize common variable fields to detect near-identical SMS templates."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    text = re.sub(r"(?:https?://|www\.)\S+", " <url> ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " <email> ", text)
    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)", " <phone> ", text
    )
    # IDs such as order references and remaining numeric values vary between
    # copies of the same legitimate or fraudulent message template.
    text = re.sub(
        r"(?<!\w)(?=[\w]*[a-z])(?=[\w]*\d)[\w]+(?!\w)", " <id> ", text
    )
    text = re.sub(r"(?<!\w)\d+(?!\w)", " <num> ", text)
    text = re.sub(r"[^\w<> ]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def frame_fingerprint(frame: pd.DataFrame, text_col: str, label_col: str) -> str:
    """Hash an evaluation set without exposing its message contents in reports."""
    records = []
    for _, row in frame.iterrows():
        key = normalize_text(row[text_col])
        label = str(row[label_col]).strip().casefold()
        records.append(f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}:{label}")
    payload = "\n".join(sorted(records)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def case_id(value: object) -> str:
    """Return a stable opaque identifier suitable for aggregate error reports."""
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()[:16]
