
import sqlite3
import hashlib
import secrets
from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# 1. DATABASE LOCATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATABASE_DIR = BASE_DIR / "database"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "tourism_users.db"


# --------------------------------------------------
# 2. DATABASE CONNECTION
# --------------------------------------------------

def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# --------------------------------------------------
# 3. PASSWORD HASHING
# --------------------------------------------------

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        310000
    )

    return salt.hex(), password_hash.hex()


# --------------------------------------------------
# 4. VERIFY PASSWORD
# --------------------------------------------------

def verify_password(password, stored_salt, stored_hash):

    salt = bytes.fromhex(stored_salt)

    _, calculated_hash = hash_password(password, salt)

    return secrets.compare_digest(
        calculated_hash,
        stored_hash
    )


# --------------------------------------------------
# 5. CREATE USERS TABLE
# --------------------------------------------------

def initialize_database():

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            user_id INTEGER PRIMARY KEY AUTOINCREMENT,

            full_name TEXT NOT NULL,

            age INTEGER NOT NULL,

            phone TEXT NOT NULL,

            email TEXT NOT NULL COLLATE NOCASE UNIQUE,

            password_salt TEXT NOT NULL,

            password_hash TEXT NOT NULL,

            created_at TEXT NOT NULL,

            updated_at TEXT NOT NULL

        )
    """)

    connection.commit()

    connection.close()

    print("Database initialized successfully!")


# --------------------------------------------------
# 6. REGISTER A NEW USER
# --------------------------------------------------

def create_user(full_name, age, phone, email, password):

    full_name = full_name.strip()
    phone = phone.strip()
    email = email.strip().lower()

    if not full_name:
        return False, "Full name is required."

    if not 13 <= int(age) <= 120:
        return False, "Age must be between 13 and 120."

    if not phone:
        return False, "Phone number is required."

    if not email:
        return False, "Email is required."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt, password_hash = hash_password(password)

    current_time = datetime.now().isoformat(timespec="seconds")

    try:

        connection = get_connection()

        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO users (
                full_name,
                age,
                phone,
                email,
                password_salt,
                password_hash,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            full_name,
            int(age),
            phone,
            email,
            salt,
            password_hash,
            current_time,
            current_time
        ))

        connection.commit()

        connection.close()

        return True, "Registration successful!"

    except sqlite3.IntegrityError:

        return False, "This email address is already registered."

    except sqlite3.Error as error:

        return False, f"Database error: {error}"


# --------------------------------------------------
# 7. AUTHENTICATE USER LOGIN
# --------------------------------------------------

def authenticate_user(email, password):

    email = email.strip().lower()

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM users
        WHERE email = ?
    """, (email,))

    user = cursor.fetchone()

    connection.close()

    if user is None:
        return None

    if verify_password(
        password,
        user["password_salt"],
        user["password_hash"]
    ):

        return {
            "user_id": user["user_id"],
            "full_name": user["full_name"],
            "age": user["age"],
            "phone": user["phone"],
            "email": user["email"]
        }

    return None


# --------------------------------------------------
# 8. GET USER PROFILE
# --------------------------------------------------

def get_user_by_id(user_id):

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT user_id, full_name, age, phone, email, created_at
        FROM users
        WHERE user_id = ?
    """, (user_id,))

    user = cursor.fetchone()

    connection.close()

    if user is None:
        return None

    return dict(user)


# --------------------------------------------------
# 9. UPDATE USER PROFILE
# --------------------------------------------------

def update_user_profile(user_id, full_name, age, phone, email):

    full_name = full_name.strip()
    phone = phone.strip()
    email = email.strip().lower()

    if not full_name:
        return False, "Full name is required."

    if not 13 <= int(age) <= 120:
        return False, "Age must be between 13 and 120."

    if not phone:
        return False, "Phone number is required."

    if not email:
        return False, "Email is required."

    current_time = datetime.now().isoformat(timespec="seconds")

    try:

        connection = get_connection()

        cursor = connection.cursor()

        cursor.execute("""
            UPDATE users
            SET full_name = ?,
                age = ?,
                phone = ?,
                email = ?,
                updated_at = ?
            WHERE user_id = ?
        """, (
            full_name,
            int(age),
            phone,
            email,
            current_time,
            user_id
        ))

        connection.commit()

        updated = cursor.rowcount

        connection.close()

        if updated == 0:
            return False, "User account not found."

        return True, "Profile updated successfully!"

    except sqlite3.IntegrityError:

        return False, "This email is already used by another account."

    except sqlite3.Error as error:

        return False, f"Database error: {error}"


# --------------------------------------------------
# 10. CHANGE PASSWORD
# --------------------------------------------------

def change_user_password(user_id, old_password, new_password):

    if len(new_password) < 8:
        return False, "New password must contain at least 8 characters."

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT password_salt, password_hash
        FROM users
        WHERE user_id = ?
    """, (user_id,))

    user = cursor.fetchone()

    if user is None:

        connection.close()

        return False, "User account not found."

    if not verify_password(
        old_password,
        user["password_salt"],
        user["password_hash"]
    ):

        connection.close()

        return False, "Current password is incorrect."

    new_salt, new_hash = hash_password(new_password)

    current_time = datetime.now().isoformat(timespec="seconds")

    cursor.execute("""
        UPDATE users
        SET password_salt = ?,
            password_hash = ?,
            updated_at = ?
        WHERE user_id = ?
    """, (
        new_salt,
        new_hash,
        current_time,
        user_id
    ))

    connection.commit()

    connection.close()

    return True, "Password changed successfully!"


# --------------------------------------------------
# 11. TEST DATABASE INITIALIZATION
# --------------------------------------------------

if __name__ == "__main__":

    initialize_database()

    print("Database file location:")
    print(DATABASE_PATH)

    print("Database setup completed.")
