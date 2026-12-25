"""
SpamShield administration API.

Admin accounts and audit records are stored in admin.db.
User accounts remain in users.db (managed by auth.py).
No public admin-signup endpoint is provided.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field

from auth import (
    DATABASE_PATH as USERS_DATABASE_PATH,
    SECRET_KEY,
    ALGORITHM,
    password_hash,
    create_access_token,
)

BASE_DIR = Path(__file__).resolve().parent
ADMIN_DATABASE_PATH = BASE_DIR / "admin.db"

router = APIRouter(prefix="/api/admin", tags=["Administration"])
admin_bearer = HTTPBearer(auto_error=False)


def utc_now_text() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_admin_db():
    connection = sqlite3.connect(ADMIN_DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_admin_database() -> None:
    ADMIN_DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_admin_db() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'blocked')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_login_at TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_type TEXT NOT NULL,
                actor_email TEXT,
                action TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT,
                message_type TEXT NOT NULL,
                prediction TEXT NOT NULL,
                model_used TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_activity_created ON activity_logs(created_at)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_prediction_created ON prediction_events(created_at)"
        )


initialize_admin_database()


def record_activity(actor_type: str, actor_email: str, action: str, details: str = "") -> None:
    """Write a short audit event; never record passwords, tokens, or message text."""
    with get_admin_db() as connection:
        connection.execute(
            """
            INSERT INTO activity_logs (actor_type, actor_email, action, details, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (actor_type, actor_email, action, details[:300], utc_now_text()),
        )


def record_prediction(user_email: str, message_type: str, prediction: str, model_used: str) -> None:
    """Record only classification metadata, not the submitted message."""
    now = utc_now_text()
    with get_admin_db() as connection:
        connection.execute(
            """
            INSERT INTO prediction_events (user_email, message_type, prediction, model_used, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_email, message_type, prediction[:100], model_used[:100], now),
        )
        connection.execute(
            """
            INSERT INTO activity_logs (actor_type, actor_email, action, details, created_at)
            VALUES ('user', ?, 'message_analyzed', ?, ?)
            """,
            (user_email, f"{message_type.upper()} analysis: {prediction}", now),
        )


class AdminLoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class UserStatusRequest(BaseModel):
    status: Literal["active", "blocked"]


def get_current_admin(
    credentials: HTTPAuthorizationCredentials = Depends(admin_bearer),
) -> dict:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Admin login is required.")
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM],
        )
        email = payload.get("sub")
        if not email or payload.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Admin access is required.")
    except JWTError as exc:
        raise HTTPException(status_code=401, detail="Admin session is invalid or expired.") from exc

    with get_admin_db() as connection:
        admin = connection.execute(
            "SELECT id, email, status FROM admins WHERE email = ?",
            (email,),
        ).fetchone()
    if admin is None or admin["status"] != "active":
        raise HTTPException(status_code=403, detail="This admin account is not active.")
    return dict(admin)


@router.post("/login")
def admin_login(request: AdminLoginRequest):
    email = request.email.strip().lower()
    with get_admin_db() as connection:
        admin = connection.execute(
            "SELECT id, email, password_hash, status FROM admins WHERE email = ?",
            (email,),
        ).fetchone()

        if admin is None or not password_hash.verify(request.password, admin["password_hash"]):
            raise HTTPException(status_code=401, detail="Incorrect admin email or password.")
        if admin["status"] != "active":
            raise HTTPException(status_code=403, detail="This admin account has been blocked.")
        connection.execute(
            "UPDATE admins SET last_login_at = ? WHERE id = ?",
            (utc_now_text(), admin["id"]),
        )

    record_activity("admin", email, "admin_login", "Administrator signed in")
    return {
        "message": "Admin login successful.",
        "access_token": create_access_token(email, role="admin"),
        "token_type": "bearer",
        "user": {"email": email, "role": "admin"},
    }


@router.get("/me")
def admin_me(current_admin: dict = Depends(get_current_admin)):
    return {"admin": {"email": current_admin["email"], "role": "admin"}}


def _users_connection():
    connection = sqlite3.connect(USERS_DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


@router.get("/overview")
def admin_overview(current_admin: dict = Depends(get_current_admin)):
    user_connection = _users_connection()
    try:
        total_users = user_connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        active_users = user_connection.execute(
            "SELECT COUNT(*) FROM users WHERE status = 'active'"
        ).fetchone()[0]
        blocked_users = user_connection.execute(
            "SELECT COUNT(*) FROM users WHERE status = 'blocked'"
        ).fetchone()[0]
        new_users_7d = user_connection.execute(
            "SELECT COUNT(*) FROM users WHERE datetime(created_at) >= datetime('now', '-7 days')"
        ).fetchone()[0]
    finally:
        user_connection.close()

    with get_admin_db() as connection:
        total_predictions = connection.execute(
            "SELECT COUNT(*) FROM prediction_events"
        ).fetchone()[0]
        spam_predictions = connection.execute(
            """
            SELECT COUNT(*) FROM prediction_events
            WHERE (upper(prediction) LIKE '%SPAM%'
                   AND upper(prediction) NOT LIKE '%NOT SPAM%')
               OR upper(prediction) LIKE '%PHISHING%'
            """
        ).fetchone()[0]
        predictions_today = connection.execute(
            "SELECT COUNT(*) FROM prediction_events WHERE date(created_at) = date('now')"
        ).fetchone()[0]
        recent_activity = connection.execute(
            "SELECT COUNT(*) FROM activity_logs WHERE datetime(created_at) >= datetime('now', '-7 days')"
        ).fetchone()[0]

    return {
        "stats": {
            "total_users": total_users,
            "active_users": active_users,
            "blocked_users": blocked_users,
            "new_users_7d": new_users_7d,
            "total_predictions": total_predictions,
            "spam_predictions": spam_predictions,
            "predictions_today": predictions_today,
            "activity_7d": recent_activity,
        }
    }


@router.get("/users")
def list_users(
    search: str = Query(default="", max_length=120),
    status: Literal["all", "active", "blocked"] = "all",
    limit: int = Query(default=100, ge=1, le=500),
    current_admin: dict = Depends(get_current_admin),
):
    connection = _users_connection()
    try:
        where = []
        params = []
        if search.strip():
            where.append("email LIKE ?")
            params.append(f"%{search.strip()}%")
        if status != "all":
            where.append("status = ?")
            params.append(status)
        query = "SELECT id, email, status, created_at FROM users"
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = connection.execute(query, params).fetchall()
        return {"users": [dict(row) for row in rows]}
    finally:
        connection.close()


@router.patch("/users/{user_id}/status")
def update_user_status(
    user_id: int,
    request: UserStatusRequest,
    current_admin: dict = Depends(get_current_admin),
):
    connection = _users_connection()
    try:
        cursor = connection.execute(
            "UPDATE users SET status = ? WHERE id = ?",
            (request.status, user_id),
        )
        connection.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="User account was not found.")
        user = connection.execute(
            "SELECT email FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        email = user["email"]
    finally:
        connection.close()

    record_activity(
        "admin",
        current_admin["email"],
        "user_status_changed",
        f"{email} was set to {request.status}",
    )
    return {"message": f"User account {request.status}.", "user_id": user_id, "status": request.status}


@router.get("/activity")
def list_activity(
    limit: int = Query(default=30, ge=1, le=200),
    current_admin: dict = Depends(get_current_admin),
):
    with get_admin_db() as connection:
        rows = connection.execute(
            """
            SELECT id, actor_type, actor_email, action, details, created_at
            FROM activity_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"activity": [dict(row) for row in rows]}


@router.get("/predictions")
def list_predictions(
    limit: int = Query(default=50, ge=1, le=200),
    current_admin: dict = Depends(get_current_admin),
):
    with get_admin_db() as connection:
        rows = connection.execute(
            """
            SELECT id, user_email, message_type, prediction, model_used, created_at
            FROM prediction_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"predictions": [dict(row) for row in rows]}
