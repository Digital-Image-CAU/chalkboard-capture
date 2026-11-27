"""SQLite storage for the website: accounts, sessions and the history of jobs.

Standard library only (sqlite3, hashlib.scrypt). One connection shared by the
threads of the server, guarded by a lock; the data is small (one row per job).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

SESSION_DAYS = 30
USERNAME = re.compile(r"^[a-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY,
    username   TEXT UNIQUE NOT NULL,
    password   TEXT NOT NULL,
    role       TEXT NOT NULL DEFAULT 'user',   -- 'user' | 'dev'
    created    REAL NOT NULL,
    last_login REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    token   TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id        TEXT PRIMARY KEY,
    user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind      TEXT NOT NULL,                    -- 'slides' | 'board' | 'video'
    filename  TEXT NOT NULL,
    size      INTEGER NOT NULL DEFAULT 0,       -- bytes uploaded
    status    TEXT NOT NULL,                    -- needs_corners | queued | running | done | error | expired
    message   TEXT NOT NULL DEFAULT '',
    params    TEXT NOT NULL DEFAULT '{}',       -- JSON: options chosen by the user
    result    TEXT NOT NULL DEFAULT '{}',       -- JSON: outputs and statistics
    created   REAL NOT NULL,
    started   REAL,
    finished  REAL
);
CREATE INDEX IF NOT EXISTS jobs_user ON jobs(user_id, created);
"""


class UserError(ValueError):
    """A problem the user can fix (shown as is in the page)."""


# --------------------------------------------------------------------------- passwords


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$")
        test = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32)
    except ValueError:
        return False
    return hmac.compare_digest(test.hex(), digest)


# --------------------------------------------------------------------------- database


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def one(self, sql: str, args: tuple = ()) -> sqlite3.Row | None:
        rows = self.query(sql, args)
        return rows[0] if rows else None

    def execute(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur.lastrowid or cur.rowcount

    # ----------------------------------------------------------------------- users

    def create_user(self, username: str, password: str, role: str = "user") -> int:
        username = username.strip().lower()
        if not USERNAME.match(username):
            raise UserError("User name: 3 to 32 characters, lowercase letters, digits, . _ -")
        if len(password) < MIN_PASSWORD:
            raise UserError(f"Password: at least {MIN_PASSWORD} characters")
        if self.one("SELECT 1 FROM users WHERE username = ?", (username,)):
            raise UserError("This user name is already taken")
        return self.execute(
            "INSERT INTO users (username, password, role, created) VALUES (?, ?, ?, ?)",
            (username, hash_password(password), role, time.time()),
        )

    def set_password(self, username: str, password: str) -> None:
        self.execute("UPDATE users SET password = ? WHERE username = ?", (hash_password(password), username))

    def authenticate(self, username: str, password: str) -> sqlite3.Row | None:
        user = self.one("SELECT * FROM users WHERE username = ?", (username.strip().lower(),))
        if user is None:
            check_password(password, hash_password("timing"))  # same cost as a real check
            return None
        if not check_password(password, user["password"]):
            return None
        self.execute("UPDATE users SET last_login = ? WHERE id = ?", (time.time(), user["id"]))
        return user

    # ----------------------------------------------------------------------- sessions

    def new_session(self, user_id: int) -> str:
        token = secrets.token_urlsafe(32)
        self.execute(
            "INSERT INTO sessions (token, user_id, expires) VALUES (?, ?, ?)",
            (token, user_id, time.time() + SESSION_DAYS * 86400),
        )
        return token

    def session_user(self, token: str | None) -> sqlite3.Row | None:
        if not token:
            return None
        return self.one(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id "
            "WHERE sessions.token = ? AND sessions.expires > ?",
            (token, time.time()),
        )

    def end_session(self, token: str | None) -> None:
        if token:
            self.execute("DELETE FROM sessions WHERE token = ?", (token,))

    # ----------------------------------------------------------------------- jobs

    def add_job(self, job_id: str, user_id: int, kind: str, filename: str, size: int,
                status: str, params: dict) -> None:
        self.execute(
            "INSERT INTO jobs (id, user_id, kind, filename, size, status, params, created) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (job_id, user_id, kind, filename, size, status, json.dumps(params), time.time()),
        )

    def update_job(self, job_id: str, **fields) -> None:
        for key in ("params", "result"):
            if key in fields:
                fields[key] = json.dumps(fields[key])
        sets = ", ".join(f"{key} = ?" for key in fields)
        self.execute(f"UPDATE jobs SET {sets} WHERE id = ?", (*fields.values(), job_id))  # noqa: S608

    def job(self, job_id: str) -> dict | None:
        row = self.one(
            "SELECT jobs.*, users.username FROM jobs JOIN users ON users.id = jobs.user_id WHERE jobs.id = ?",
            (job_id,),
        )
        return job_dict(row) if row else None

    def jobs(self, user_id: int | None = None, limit: int = 200) -> list[dict]:
        sql = "SELECT jobs.*, users.username FROM jobs JOIN users ON users.id = jobs.user_id"
        args: tuple = ()
        if user_id is not None:
            sql += " WHERE jobs.user_id = ?"
            args = (user_id,)
        return [job_dict(r) for r in self.query(sql + " ORDER BY jobs.created DESC LIMIT ?", (*args, limit))]

    def interrupt_unfinished(self) -> None:
        """After a restart, queued and running jobs will never finish."""
        self.execute(
            "UPDATE jobs SET status = 'error', message = 'Interrupted by a server restart', finished = ? "
            "WHERE status IN ('queued', 'running')",
            (time.time(),),
        )


def job_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["params"] = json.loads(d["params"] or "{}")
    d["result"] = json.loads(d["result"] or "{}")
    return d
