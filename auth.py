"""
SpamShield authentication API with security-question password recovery.

Routes:
POST /api/auth/signup
POST /api/auth/login
POST /api/auth/forgot-password
POST /api/auth/verify-security
POST /api/auth/reset-password
POST /api/auth/security-questions/setup
GET  /api/auth/me

Keep this file beside backend.py and users.db.
Existing users table and account records are preserved.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
import logging

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pwdlib import PasswordHash
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = Path(__import__("os").getenv("SPAMSHIELD_DATA_DIR", str(BASE_DIR))).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = DATA_DIR / "users.db"

SECRET_KEY = __import__("os").getenv(
    "SPAMSHIELD_SECRET_KEY",
    "LOCAL-DEV-ONLY-CHANGE-BEFORE-DEPLOYMENT",
)
if SECRET_KEY == "LOCAL-DEV-ONLY-CHANGE-BEFORE-DEPLOYMENT":
    logging.getLogger("spamshield.auth").warning(
        "Using development SECRET_KEY. Set SPAMSHIELD_SECRET_KEY in .env."
    )

ALGORITHM = "HS256"
TOKEN_EXPIRY_MINUTES = 60
RESET_TOKEN_EXPIRY_MINUTES = 10
MAX_SECURITY_ATTEMPTS = 5
LOCKOUT_MINUTES = 15

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger("spamshield.auth")


# Use fixed question IDs so the frontend cannot submit arbitrary question text.
SECURITY_QUESTIONS = [
    {"id": "childhood_nickname", "question": "What was your childhood nickname?"},
    {"id": "first_school", "question": "What was the name of your first school?"},
    {"id": "childhood_friend", "question": "What was the first name of your childhood best friend?"},
    {"id": "favourite_teacher", "question": "What was the name of your favourite teacher?"},
    {"id": "birth_city", "question": "In which city were you born?"},
    {"id": "favourite_subject", "question": "What was your favourite subject in school?"},
]
QUESTION_BY_ID = {item["id"]: item["question"] for item in SECURITY_QUESTIONS}


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    """Create new tables safely; do not delete or recreate existing users."""
    with get_db() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Safe migration for databases created before account status existed.
        user_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)").fetchall()
        }
        if "status" not in user_columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"
            )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_security_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                question_id TEXT NOT NULL,
                answer_hash TEXT NOT NULL,
                UNIQUE(user_id, question_id),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS security_recovery_attempts (
                email TEXT PRIMARY KEY COLLATE NOCASE,
                attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS security_reset_tokens (
                email TEXT PRIMARY KEY COLLATE NOCASE,
                token_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL
            )
            """
        )


initialize_database()


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class SecurityAnswer(BaseModel):
    question_id: str = Field(min_length=1, max_length=64)
    answer: str = Field(min_length=2, max_length=100)


class SignupRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    security_questions: list[SecurityAnswer]


class AuthRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)


class VerifySecurityRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    answers: list[SecurityAnswer]


class ResetPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    reset_token: str = Field(min_length=20, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_email(email: str) -> str:
    normalized = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", normalized):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    return normalized


def normalize_answer(answer: str) -> str:
    """Make harmless capitalization and extra-space differences irrelevant."""
    return " ".join(answer.strip().casefold().split())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(email: str, role: str = "user") -> str:
    """Create a signed session token with an explicit account role."""
    expiry = utc_now() + timedelta(minutes=TOKEN_EXPIRY_MINUTES)
    return jwt.encode(
        {"sub": email, "role": role, "exp": expiry},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def get_security_question_status(user_id: int) -> bool:
    with get_db() as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total FROM user_security_questions WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return row["total"] == 3


# ---------------------------------------------------------------------------
# Authentication dependency
# ---------------------------------------------------------------------------

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Please log in to continue.")
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )
        email = payload.get("sub")
        token_role = payload.get("role", "user")  # Backward-compatible with earlier user tokens.
        if not email or token_role != "user":
            raise HTTPException(status_code=403, detail="A user account is required.")
    except JWTError as exc:
        raise HTTPException(
            status_code=401,
            detail="Session expired or token is invalid.",
        ) from exc

    with get_db() as connection:
        user = connection.execute(
            "SELECT id, email, created_at, status FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found.")
    if user["status"] != "active":
        raise HTTPException(status_code=403, detail="This user account has been blocked.")
    return dict(user)


# ---------------------------------------------------------------------------
# Signup and login
# ---------------------------------------------------------------------------

def save_security_answers(connection, user_id: int, questions: list[SecurityAnswer]) -> None:
    for item in questions:
        normalized = normalize_answer(item.answer)
        connection.execute(
            """
            INSERT INTO user_security_questions (user_id, question_id, answer_hash)
            VALUES (?, ?, ?)
            """,
            (user_id, item.question_id, password_hash.hash(normalized)),
        )


@router.get("/security-question-options")
def security_question_options():
    return {"questions": SECURITY_QUESTIONS}


@router.post("/signup")
def signup(request: SignupRequest):
    email = normalize_email(request.email)
    question_ids = [item.question_id for item in request.security_questions]
    if len(question_ids) != 3 or len(set(question_ids)) != 3:
        raise HTTPException(status_code=422, detail="Select exactly 3 different security questions.")
    if any(question_id not in QUESTION_BY_ID for question_id in question_ids):
        raise HTTPException(status_code=422, detail="One or more security questions are invalid.")
    hashed_password = password_hash.hash(request.password)
    try:
        with get_db() as connection:
            cursor = connection.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                (email, hashed_password),
            )
            save_security_answers(connection, cursor.lastrowid, request.security_questions)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists.",
        ) from exc

    try:
        from admin import record_activity
        record_activity("user", email, "user_signup", "New user account created")
    except Exception:
        logger.exception("Could not write user signup audit event")

    return {
        "message": "Account created successfully. Please log in.",
        "user": {"email": email, "role": "user"},
    }


@router.post("/login")
def login(request: AuthRequest):
    email = normalize_email(request.email)
    with get_db() as connection:
        user = connection.execute(
            "SELECT id, email, password_hash, status FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    if user is None or not password_hash.verify(request.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    if user["status"] != "active":
        raise HTTPException(status_code=403, detail="This user account has been blocked. Contact the administrator.")

    try:
        from admin import record_activity
        record_activity("user", email, "user_login", "User signed in")
    except Exception:
        logger.exception("Could not write user login audit event")

    return {
        "message": "Login successful.",
        "access_token": create_access_token(email, role="user"),
        "token_type": "bearer",
        "user": {
            "email": email,
            "role": "user",
            "has_security_questions": get_security_question_status(user["id"]),
        },
    }


# ---------------------------------------------------------------------------
# Security questions setup for existing accounts
# ---------------------------------------------------------------------------

@router.post("/security-questions/setup")
def setup_security_questions(
    questions: list[SecurityAnswer],
    current_user: dict = Depends(get_current_user),
):
    ids = [item.question_id for item in questions]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise HTTPException(status_code=422, detail="Select exactly 3 different questions.")
    if any(question_id not in QUESTION_BY_ID for question_id in ids):
        raise HTTPException(status_code=422, detail="One or more questions are invalid.")

    with get_db() as connection:
        connection.execute(
            "DELETE FROM user_security_questions WHERE user_id = ?",
            (current_user["id"],),
        )
        save_security_answers(connection, current_user["id"], questions)

    return {"message": "Security questions saved successfully."}


# ---------------------------------------------------------------------------
# Forgot password: fetch the user's registered questions
# ---------------------------------------------------------------------------

@router.post("/forgot-password")
def forgot_password(request: ForgotPasswordRequest):
    email = normalize_email(request.email)
    with get_db() as connection:
        user = connection.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,),
        ).fetchone()

        if user is None:
            return {
                "message": "If this account exists, its security questions are available.",
                "questions": [],
            }

        rows = connection.execute(
            """
            SELECT question_id FROM user_security_questions
            WHERE user_id = ? ORDER BY id
            """,
            (user["id"],),
        ).fetchall()

    if len(rows) != 3:
        return {
            "message": "Security questions have not been configured for this account. Please contact the administrator.",
            "questions": [],
        }

    return {
        "message": "Answer all three security questions.",
        "questions": [
            {"id": row["question_id"], "question": QUESTION_BY_ID[row["question_id"]]}
            for row in rows
        ],
    }


# ---------------------------------------------------------------------------
# Verify answers and issue a short-lived reset token
# ---------------------------------------------------------------------------

@router.post("/verify-security")
def verify_security(request: VerifySecurityRequest):
    email = normalize_email(request.email)
    submitted = {item.question_id: normalize_answer(item.answer) for item in request.answers}

    if len(request.answers) != 3 or len(submitted) != 3:
        raise HTTPException(status_code=400, detail="Answer all three security questions.")

    now = utc_now()
    reset_token = secrets.token_urlsafe(32)

    with get_db() as connection:
        attempt = connection.execute(
            "SELECT attempts, locked_until FROM security_recovery_attempts WHERE email = ?",
            (email,),
        ).fetchone()

        if attempt and attempt["locked_until"]:
            try:
                locked_until = datetime.fromisoformat(attempt["locked_until"])
                if now < locked_until:
                    raise HTTPException(
                        status_code=429,
                        detail="Too many incorrect attempts. Try again after 15 minutes.",
                    )
            except ValueError:
                pass

        user = connection.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,),
        ).fetchone()

        stored_rows = []
        if user:
            stored_rows = connection.execute(
                """
                SELECT question_id, answer_hash
                FROM user_security_questions WHERE user_id = ?
                """,
                (user["id"],),
            ).fetchall()

        correct = len(stored_rows) == 3 and set(submitted) == {
            row["question_id"] for row in stored_rows
        }
        if correct:
            for row in stored_rows:
                if not password_hash.verify(
                    submitted[row["question_id"]],
                    row["answer_hash"],
                ):
                    correct = False
                    break

        if not correct:
            attempts = (attempt["attempts"] if attempt else 0) + 1
            locked_until = (
                (now + timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
                if attempts >= MAX_SECURITY_ATTEMPTS
                else None
            )
            connection.execute(
                """
                INSERT INTO security_recovery_attempts (email, attempts, locked_until)
                VALUES (?, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    attempts = excluded.attempts,
                    locked_until = excluded.locked_until
                """,
                (email, attempts, locked_until),
            )
            # Persist failed-attempt counters before returning the HTTP error.
            connection.commit()
            raise HTTPException(
                status_code=401,
                detail="The email or security answers are incorrect.",
            )

        connection.execute(
            """
            INSERT INTO security_recovery_attempts (email, attempts, locked_until)
            VALUES (?, 0, NULL)
            ON CONFLICT(email) DO UPDATE SET attempts = 0, locked_until = NULL
            """,
            (email,),
        )
        connection.execute(
            """
            INSERT INTO security_reset_tokens (email, token_hash, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(email) DO UPDATE SET
                token_hash = excluded.token_hash,
                expires_at = excluded.expires_at
            """,
            (
                email,
                token_digest(reset_token),
                (now + timedelta(minutes=RESET_TOKEN_EXPIRY_MINUTES)).isoformat(),
            ),
        )

    return {
        "message": "Security answers verified. You can now reset your password.",
        "reset_token": reset_token,
    }


# ---------------------------------------------------------------------------
# Reset password
# ---------------------------------------------------------------------------

@router.post("/reset-password")
def reset_password(request: ResetPasswordRequest):
    email = normalize_email(request.email)
    now = utc_now()

    with get_db() as connection:
        row = connection.execute(
            """
            SELECT token_hash, expires_at
            FROM security_reset_tokens WHERE email = ?
            """,
            (email,),
        ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=400,
                detail="Password reset session is invalid or expired. Start again.",
            )

        try:
            expires_at = datetime.fromisoformat(row["expires_at"])
        except ValueError:
            expires_at = now - timedelta(seconds=1)

        if now >= expires_at or not hmac.compare_digest(
            row["token_hash"],
            token_digest(request.reset_token),
        ):
            raise HTTPException(
                status_code=400,
                detail="Password reset session is invalid or expired. Start again.",
            )

        connection.execute(
            "UPDATE users SET password_hash = ? WHERE email = ?",
            (password_hash.hash(request.new_password), email),
        )
        connection.execute(
            "DELETE FROM security_reset_tokens WHERE email = ?",
            (email,),
        )
        connection.execute(
            "DELETE FROM security_recovery_attempts WHERE email = ?",
            (email,),
        )

    return {"message": "Password changed successfully. Please log in again."}


# ---------------------------------------------------------------------------
# Current user
# ---------------------------------------------------------------------------

@router.get("/me")
def my_profile(current_user: dict = Depends(get_current_user)):
    return {
        "user": {
            "email": current_user["email"],
            "role": "user",
            "has_security_questions": get_security_question_status(current_user["id"]),
        }
    }
