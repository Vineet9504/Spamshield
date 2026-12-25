"""Create an administrator account in admin.db using an interactive prompt."""

import getpass
import re
import sqlite3

from admin import get_admin_db
from auth import password_hash


def main():
    email = input("Admin email: ").strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise SystemExit("Please enter a valid email address.")

    password = getpass.getpass("Admin password (minimum 12 characters): ")
    confirm = getpass.getpass("Confirm admin password: ")
    if len(password) < 12:
        raise SystemExit("Use at least 12 characters for an admin password.")
    if password != confirm:
        raise SystemExit("Passwords do not match.")

    hashed = password_hash.hash(password)
    try:
        with get_admin_db() as connection:
            connection.execute(
                "INSERT INTO admins (email, password_hash) VALUES (?, ?)",
                (email, hashed),
            )
    except sqlite3.IntegrityError:
        raise SystemExit("An admin account with that email already exists.")

    print(f"Admin account created for {email}.")
    print("Sign in using the Admin role on the SpamShield login page.")


if __name__ == "__main__":
    main()
