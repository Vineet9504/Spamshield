from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Literal
from urllib.parse import urlsplit

import joblib
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from auth import get_current_user, router as auth_router
from admin import router as admin_router, record_prediction

BASE_DIR = Path(__file__).parent

app = FastAPI(title="Spam Detection API")
app.include_router(auth_router)
app.include_router(admin_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ] + ([os.environ["SPAMSHIELD_DESKTOP_ORIGIN"]] if os.environ.get("SPAMSHIELD_DESKTOP_ORIGIN") else []),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    message_type: Literal["sms", "email"] = "sms"


@lru_cache(maxsize=4)
def load_model(filename: str):
    """Load and cache a model file from the project root."""
    model_path = BASE_DIR / filename
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {filename}")
    return joblib.load(model_path)


def get_model_classes(model):
    """Get class labels from a standalone estimator or sklearn Pipeline."""
    if hasattr(model, "classes_"):
        return model.classes_

    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "classes_"):
                return step.classes_

    raise ValueError("Could not find the model's class labels.")


def get_scores(model, message):
    """Return predict_proba scores as percentages, if supported."""
    if not hasattr(model, "predict_proba"):
        return {}

    probabilities = model.predict_proba([message])[0]
    classes = get_model_classes(model)
    return {
        str(label).lower(): round(float(score) * 100, 2)
        for label, score in zip(classes, probabilities)
    }


# These are context signals, not proof that a message is legitimate.
TRANSACTION_PATTERNS = [
    r"\ba/c\b",
    r"\bavlbal\b",
    r"\bcredited\b",
    r"\bdebited\b",
    r"\btransactions?\b",
    r"\baccount balance\b",
    r"\bupi\b",
    r"\bneft\b",
    r"\bimps\b",
    r"\baccount ending\b",
    r"\byono\b",
    r"\batm transfer\b",
    r"\btransfer to\b",
    r"\bwithdrawal\b",
]

# Promotional content patterns must be defined separately.
PROMOTION_PATTERNS = (
    r"\b(?:discount|sale|special offer|limited[- ]time offer|buy now)\b",
    r"\b(?:win|winner|prize|reward|cashback|free recharge)\b",
    r"\b(?:earn money|work from home|job offer|registration fee)\b",
    r"\b(?:subscribe|renew now|upgrade now|shop now|deal of the day)\b",
)

RISK_PATTERNS = {
    "URL or web link": (
        r"(?:https?://|www\.)\S+"
        r"|\b[a-z0-9-]+\.(?:com|net|org|in|co|uk|info|"
        r"xyz|top|link|click|site|online|example|invalid)\b"
    ),

    "Credential request": (
        r"\b(?:share|send|enter|provide|confirm|submit|reveal)\s+"
        r"(?:your\s+)?(?:otp|one[- ]time password|upi pin|"
        r"pin|password|cvv|card details|verification code)\b"
        r"|\b(?:otp|upi pin|pin|password|cvv|card details|verification code)\b"
        r".{0,30}\b(?:bhej(?:e|o)|bataye|share kare|darj kare)\b"
        r"|\b(?:bhej(?:e|o)|bataye|share kare|darj kare)\b"
        r".{0,30}\b(?:otp|upi pin|pin|password|cvv|card details)\b"
        r"|(?:ओटीपी|यूपीआई पिन|पिन|पासवर्ड|सीवीवी).{0,25}"
        r"(?:भेजें|बताएं|साझा करें|दर्ज करें|शेयर करें)"
        r"|(?:भेजें|बताएं|साझा करें|दर्ज करें|शेयर करें).{0,25}"
        r"(?:ओटीपी|यूपीआई पिन|पिन|पासवर्ड|सीवीवी)"
    ),

    "Fee or payment request": (
        r"\b(?:pay|send|deposit)\b.{0,60}"
        r"\b(?:fee|charge|tax|registration|processing)\b"
        r"|(?:भुगतान करें|जमा करें|भेजें).{0,50}(?:फीस|शुल्क|चार्ज|कर)"
    ),

    "Prize or reward claim": (
        r"\b(?:claim|unlock|redeem)\b.{0,60}"
        r"\b(?:prize|reward|bonus|wallet)\b"
        r"|(?:इनाम|लॉटरी|पुरस्कार|रिवॉर्ड).{0,60}(?:दावा करें|पाने के लिए|जीते)"
        r"|(?:दावा करें|पाने के लिए).{0,60}(?:इनाम|लॉटरी|पुरस्कार|रिवॉर्ड)"
    ),

    "Threat with requested action": (
        r"\b(?:account|sim|card)\b.{0,40}"
        r"\b(?:blocked|suspended|deactivated|expired)\b.{0,60}"
        r"\b(?:click|verify|update|visit|send|enter|provide|pay)\b"
        r"|(?:खाता|सिम|कार्ड).{0,40}(?:बंद|ब्लॉक|निलंबित|समाप्त).{0,60}"
        r"(?:क्लिक|सत्यापित|अपडेट|भेजें|दर्ज करें|भुगतान करें)"
    ),
}

def get_transaction_signals(message):
    text = message.lower()
    return [
        pattern
        for pattern in TRANSACTION_PATTERNS
        if re.search(pattern, text)
    ]


def get_risk_signals(message):
    """Find heuristic risk indicators. These can have false positives."""
    text = message.lower()
    found = []

    for name, pattern in RISK_PATTERNS.items():
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if name == "Credential request":
                # Do not interpret safety advice such as "Do not share your OTP"
                # or "never reveal your password" as a request for credentials.
                prefix = text[max(0, match.start() - 60):match.start()]
                if re.search(
                    r"(?:\bdo not\b|\bdon't\b|\bnever\b)\s*$",
                    prefix,
                ):
                    continue

            found.append(name)
            break

    return found


def has_strong_scam_evidence(risk_signals):
    """Combine several heuristic indicators into stronger scam evidence."""
    signals = set(risk_signals)

    # A direct request to disclose credentials is a high-risk signal.
    if "Credential request" in signals:
        return True

    # Threat + web link is stronger than either signal alone.
    if "URL or web link" in signals and "Threat with requested action" in signals:
        return True

    # A prize claim combined with an advance fee request is suspicious.
    if "Prize or reward claim" in signals and "Fee or payment request" in signals:
        return True

    return False

def has_clear_promotional_content(message):
    text = message.lower()
    return any(re.search(pattern, text) for pattern in PROMOTION_PATTERNS)
def looks_like_structured_transaction_alert(message):
    """Recognize common transaction-notification structure, not sender identity."""
    text = message.lower()
    if not get_transaction_signals(message):
        return False

    indicators = [
        # Amount
        bool(re.search(
            r"\b(?:rs\.?|inr)\s*[\d,]+(?:\.\d{1,2})?|₹\s*[\d,]+",
            text,
        )),
        # Masked account identifier such as Ac Xx2212 or A/c ending 2212
        bool(re.search(
            r"\b(?:a/c|ac|account)\s*(?:no\.?\s*)?"
            r"[:#-]?\s*(?:x{2,}|\*{2,})\s*\d{2,6}",
            text,
        )),
        # Transaction/reference ID
        bool(re.search(
            r"\b(?:ref(?:erence)?|imps ref|neft ref)"
            r"\s*(?:no\.?\s*)?[:#-]?\s*[a-z0-9-]{4,}",
            text,
        )),
        # Transaction terminology
        bool(re.search(
            r"\b(?:imps|neft|rtgs|atm|debited|credited|"
            r"transfer|transferred|withdrawal)\b",
            text,
        )),
        # Common bank alert wording
        bool(re.search(
            r"\b(?:if not done by you|if you did not make|"
            r"automated transaction alert|available balance)\b",
            text,
        )),
    ]
    return sum(indicators) >= 2


def looks_like_official_exam_notice(message, risk_signals):
    """Recognize informational exam notices on an exact Indian government host."""
    text = message.lower()
    if not re.search(
        r"\b(?:admit card|hall ticket|exam(?:ination)?|exam date|result)\b",
        text,
    ):
        return False

    # A government-looking link is not enough if the message also asks for
    # credentials, money, or urgent account action.
    non_link_risks = set(risk_signals) - {"URL or web link"}
    if non_link_risks or has_strong_scam_evidence(risk_signals):
        return False

    for raw_url in re.findall(r"https?://[^\s<>]+", message, flags=re.IGNORECASE):
        candidate = raw_url.rstrip(".,;:!?)]}")
        try:
            host = (urlsplit(candidate).hostname or "").lower().rstrip(".")
        except ValueError:
            continue

        # Check the parsed hostname suffix, not whether the text merely
        # contains 'gov.in' (e.g. ssc.gov.in.attacker.example).
        if host.endswith(".gov.in") or host.endswith(".nic.in"):
            return True

    return False


def looks_like_courier_pickup_notice(message, risk_signals):
    """Recognize pickup codes shared only at handover, not credential theft."""
    text = message.lower()
    has_pickup_code = bool(re.search(r"\b(?:pickup|pick-up)\s+code\b", text))
    has_delivery_context = bool(re.search(
        r"\b(?:delivery partner|courier partner|shadowfax|doorstep)\b",
        text,
    ))
    has_safe_handover_instruction = bool(re.search(
        r"\b(?:only when|only if)\b.{0,50}\b(?:doorstep|arriv|handover)\b",
        text,
    ))

    # Links and other risk indicators prevent this contextual classification.
    return (
        has_pickup_code
        and has_delivery_context
        and has_safe_handover_instruction
        and not risk_signals
    )


def looks_like_service_closure_notice(message, risk_signals):
    """Recognize a service completion code message without authenticating it."""
    text = message.lower()
    has_service_record = bool(re.search(
        r"\b(?:service request|service job|repair request)\b", text
    ))
    has_completion = bool(re.search(
        r"\b(?:completed|closed|resolved)\b", text
    ))
    has_closure_code = bool(re.search(
        r"\bclosure code\b.{0,100}\b(?:service expert|technician|engineer)\b",
        text,
    ))
    return (
        has_service_record
        and has_completion
        and has_closure_code
        and not risk_signals
    )


def looks_like_courier_feedback_notice(message, risk_signals):
    """Recognize a delivered-parcel feedback request without trusting its link."""
    text = message.lower()
    has_carrier = bool(re.search(
        r"\b(?:blue\s*dart|dtdc|delhivery|ecom\s*express|"
        r"xpressbees|shadowfax)\b",
        text,
    ))
    has_tracking_reference = bool(re.search(
        r"\b(?:awb|air waybill|tracking (?:number|id)|waybill)\b",
        text,
    ))
    has_delivery_confirmation = bool(re.search(
        r"\b(?:delivered|delivery completed|successfully delivered)\b",
        text,
    ))
    has_service_feedback = bool(re.search(
        r"\b(?:rate|review|feedback)\b.{0,60}\b"
        r"(?:our\s+)?(?:delivery|service|experience)\b",
        text,
    ))
    non_link_risks = set(risk_signals) - {"URL or web link"}

    return (
        has_carrier
        and has_tracking_reference
        and has_delivery_confirmation
        and has_service_feedback
        and not non_link_risks
    )


def looks_like_recruitment_credentials_notice(message, risk_signals):
    """Recognize a structured recruitment credential notice with no action request."""
    text = message.lower()
    has_candidate_context = bool(re.search(
        r"\b(?:dear\s+candidate|candidate)\b", text
    ))
    has_recruitment_context = bool(re.search(
        r"\b(?:recruitment|recruiting|application form)\b", text
    ))
    has_login_context = bool(re.search(
        r"\b(?:login|log-in)\s+credentials?\b", text
    ))
    has_user_id = bool(re.search(r"\buser\s*id\b|\buserid\b", text))
    has_password = bool(re.search(r"\bpassword\b", text))
    has_formal_closing = bool(re.search(r"\bregards\b", text))
    requests_action = bool(re.search(
        r"\b(?:reply|send|share|enter|click|verify|confirm|provide|"
        r"submit|pay|deposit|register|claim)\b",
        text,
    ))

    return (
        has_candidate_context
        and has_recruitment_context
        and has_login_context
        and has_user_id
        and has_password
        and has_formal_closing
        and not requests_action
        and not risk_signals
    )


def looks_like_pay_later_bill_reminder(message, risk_signals):
    """Recognize a routine invoice reminder; this does not verify its sender."""
    text = message.lower()
    return (
        "pay later" in text
        and bool(re.search(r"\bbill\b", text))
        and bool(re.search(r"\bdue on\b", text))
        and "ignore if already paid" in text
        and "flipkart finance" in text
        and "customercare" not in text
        and "Credential request" not in risk_signals
        and "Threat with requested action" not in risk_signals
        and "Prize or reward claim" not in risk_signals
    )


def looks_like_transaction_cancellation(message, risk_signals):
    """Recognize a completed cancellation notice with no call to action."""
    text = message.lower()
    return (
        bool(re.search(r"\btransaction\b", text))
        and bool(re.search(r"\b(?:cancelled|canceled)\b", text))
        and not risk_signals
        and not re.search(
            r"\b(?:click|pay|send|share|enter|provide|verify|claim)\b",
            text,
        )
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Spam Detection API"}


@app.post("/api/predict")
def predict(
    request: PredictionRequest,
    current_user: dict = Depends(get_current_user),
):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please enter a message.")

    # Keep response fields initialized for both SMS and email requests.
    scores = {}
    smishing_scores = {}
    transaction_signals = []
    risk_signals = []
    review_required = False
    threshold = None

    try:
        if request.message_type == "sms":
            # General SMS classification plus a separately displayed smishing signal.
            general_model = load_model("sms_svm_model.pkl")
            raw_prediction = str(general_model.predict([message])[0]).lower()

            if raw_prediction == "ham":
                model_prediction = "NOT SPAM"
            elif raw_prediction == "spam":
                model_prediction = "SPAM"
            else:
                raise ValueError(f"Unexpected general SMS label: {raw_prediction}")

            scores = get_scores(general_model, message)

            smishing_model = load_model("sms_smishing_model.pkl")
            smishing_raw = int(smishing_model.predict([message])[0])
            if smishing_raw not in (0, 1):
                raise ValueError(f"Unexpected smishing label: {smishing_raw}")
            smishing_scores = get_scores(smishing_model, message)

            transaction_signals = get_transaction_signals(message)
            risk_signals = get_risk_signals(message)
            strong_scam = has_strong_scam_evidence(risk_signals)
            structured_alert = looks_like_structured_transaction_alert(message)
            official_exam_notice = looks_like_official_exam_notice(message, risk_signals)
            courier_pickup_notice = looks_like_courier_pickup_notice(message, risk_signals)
            service_closure_notice = looks_like_service_closure_notice(message, risk_signals)
            courier_feedback_notice = looks_like_courier_feedback_notice(message, risk_signals)
            recruitment_credentials_notice = looks_like_recruitment_credentials_notice(message, risk_signals)
            bill_reminder = looks_like_pay_later_bill_reminder(message, risk_signals)
            transaction_cancellation = looks_like_transaction_cancellation(message, risk_signals)

            # Final SMS result is always binary. Explicit scam evidence wins;
            # known benign notification templates then override noisy source labels.
            if strong_scam:
                display_status = "SPAM"
                note = (
                    "This message contains a high-risk request pattern. Do not "
                    "follow it; verify through an official channel."
                )
            elif official_exam_notice:
                display_status = "NOT SPAM"
                note = (
                    "This resembles an informational exam notice on a government "
                    "domain. The sender is not authenticated; open the official "
                    "site yourself if you need to verify it."
                )
            elif courier_pickup_notice:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a delivery handover message. Share a pickup "
                    "code only when the delivery partner is physically at your "
                    "door; the sender itself has not been authenticated."
                )
            elif service_closure_notice:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a service-completion notification. Share a "
                    "closure code only after confirming that you requested the "
                    "service and recognize the assigned technician."
                )
            elif courier_feedback_notice:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a delivered-order feedback notice. The sender "
                    "and shortened link are not authenticated; open the courier's "
                    "official app or website directly if you want to rate the service."
                )
            elif recruitment_credentials_notice:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a recruitment account-details notice, not a "
                    "request to disclose a password. The sender is not authenticated; "
                    "change the displayed password through the official recruitment portal."
                )
            elif bill_reminder:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a routine Pay Later bill reminder. The sender "
                    "and payment link are not authenticated; check the bill in the "
                    "official app before paying."
                )
            elif transaction_cancellation:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a transaction-cancellation status message "
                    "with no request to pay or disclose credentials. Verify it in "
                    "the official app if the transaction is unfamiliar."
                )
            elif structured_alert and not risk_signals:
                display_status = "NOT SPAM"
                note = (
                    "This resembles a structured transaction notification. Its "
                    "sender is not authenticated; check the official app if the "
                    "transaction is unfamiliar."
                )
            else:
                display_status = model_prediction
                if display_status == "SPAM":
                    note = (
                        "The general SMS model classified this message as spam. "
                        "This label can include bulk promotions and does not by "
                        "itself prove fraud."
                    )
                else:
                    note = (
                        "The general SMS model did not classify this message as "
                        "spam. This does not authenticate the sender or prove "
                        "that a link is safe."
                    )

            model_used = "Linear SVM + Smishing Signals"
            review_required = False

        else:
            # Email model remains independent from the SMS classifiers.
            email_model = load_model("email_spam_model.pkl")
            raw_email_prediction = int(email_model.predict([message])[0])
            email_labels = {
                0: "HAM (Normal Email)",
                1: "PHISHING EMAIL",
                2: "SPAM EMAIL",
            }
            if raw_email_prediction not in email_labels:
                raise ValueError("Unexpected Email model label.")

            model_prediction = email_labels[raw_email_prediction]
            display_status = model_prediction
            scores = get_scores(email_model, message)
            model_used = "Email Model"
            note = (
                "Email classification is an estimate and does not prove "
                "that a message is safe or fraudulent."
            )

        result = {
            "prediction": display_status,
            "model_prediction": model_prediction,
            "model_used": model_used,
            "scores": scores,
            "smishing_scores": smishing_scores,
            "transaction_signals": transaction_signals,
            "risk_signals": risk_signals,
            "threshold": threshold,
            "review_required": review_required,
            "note": note,
        }
        try:
            # Store classification metadata only; never save the submitted message.
            record_prediction(
                current_user["email"],
                request.message_type,
                display_status,
                model_used,
            )
        except Exception:
            import logging
            logging.getLogger("spamshield").exception(
                "Prediction succeeded but admin analytics logging failed."
            )
        return result

    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}",
        )
