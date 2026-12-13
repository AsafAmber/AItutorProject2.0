"""Per-student accounts that keep chats, homework progress and API keys on the server.

Storage: PostgreSQL when TUTOR_DATABASE_URL (or the older
HOMEWORK_PROGRESS_DATABASE_URL) is set; otherwise one JSON file per student in
db/user_data/ (fine on a personal computer, but Streamlit Cloud deletes local
files when the app restarts, so use a database there).

Security:
- Passwords are never stored, only a salted scrypt hash.
- API keys are encrypted with a key derived from the student's own password.
  The server cannot read them without that password, so a leaked database does
  not leak keys. The derived key lives only in the student's session.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import homework_progress as progress_store

USER_DIR = Path(__file__).resolve().parent / "db" / "user_data"
USERNAME_RE = re.compile(r"[A-Za-z0-9_.\-א-ת]{3,40}")
MIN_PASSWORD = 6
MAX_MESSAGES_PER_CHAT = 60
MAX_PAYLOAD_BYTES = 5 * 1024 * 1024
# Session-state keys of the sidebar API key fields.
KEY_FIELDS = ("openai_key", "openrouter_key", "github_token",
              "translation_openai_key", "translation_openrouter_key")
_SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


class AccountError(ValueError):
    """A sign-in or sign-up problem to show to the student."""


class StorageError(OSError):
    """The account storage could not be reached."""


# ── storage backend ─────────────────────────────────────────────────────────

def database_url() -> str:
    return (os.getenv("TUTOR_DATABASE_URL") or os.getenv("HOMEWORK_PROGRESS_DATABASE_URL") or "").strip()


@contextmanager
def _connection(url: str):
    try:
        import psycopg
    except ImportError as exc:
        raise StorageError("PostgreSQL storage requires psycopg") from exc
    try:
        with psycopg.connect(url, connect_timeout=5) as connection:
            yield connection
    except psycopg.Error as exc:
        raise StorageError("Account storage is unavailable") from exc


@lru_cache(maxsize=4)
def _prepare(url: str) -> None:
    with _connection(url) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(7045026758405221812)")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS tutor_users (
                username TEXT PRIMARY KEY,
                record TEXT NOT NULL
            )
        """)


def _user_path(username: str, directory: Path | None) -> Path:
    directory = directory or Path(os.getenv("TUTOR_USER_DIR") or USER_DIR).expanduser()
    # Hash the name so any (Hebrew) username is a safe file name.
    return directory / (hashlib.sha256(username.encode("utf-8")).hexdigest() + ".json")


def _read_record(username: str, directory: Path | None = None) -> dict | None:
    url = database_url() if directory is None else ""
    if url:
        _prepare(url)
        with _connection(url) as connection:
            row = connection.execute("SELECT record FROM tutor_users WHERE username = %s",
                                     (username,)).fetchone()
        return json.loads(row[0]) if row else None
    path = _user_path(username, directory)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StorageError("Account storage is unavailable") from exc


def _write_record(username: str, record: dict, directory: Path | None = None,
                  create: bool = False) -> None:
    payload = json.dumps(record, ensure_ascii=False)
    url = database_url() if directory is None else ""
    if url:
        _prepare(url)
        with _connection(url) as connection:
            if create:
                inserted = connection.execute(
                    "INSERT INTO tutor_users (username, record) VALUES (%s, %s) "
                    "ON CONFLICT (username) DO NOTHING", (username, payload)).rowcount
                if not inserted:
                    raise AccountError("taken")
            else:
                connection.execute("UPDATE tutor_users SET record = %s WHERE username = %s",
                                   (payload, username))
        return
    path = _user_path(username, directory)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if create:
            try:  # exclusive create: two people cannot claim the same name
                with open(path, "x", encoding="utf-8") as handle:
                    handle.write(payload)
            except FileExistsError:
                raise AccountError("taken") from None
            return
        fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    except AccountError:
        raise
    except OSError as exc:
        raise StorageError("Account storage is unavailable") from exc


# ── passwords and key encryption ────────────────────────────────────────────

def normalize_username(username: str) -> str:
    username = (username or "").strip().casefold()
    if not USERNAME_RE.fullmatch(username):
        raise AccountError("bad_username")
    return username


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, maxmem=64 * 1024 * 1024, **_SCRYPT)


def _fernet(secret: bytes):
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(secret))


def create_account(username: str, password: str, directory: Path | None = None) -> bytes:
    """Create an account; return the session's key-encryption secret."""
    username = normalize_username(username)
    if len(password or "") < MIN_PASSWORD:
        raise AccountError("short_password")
    login_salt, key_salt = secrets.token_bytes(16), secrets.token_bytes(16)
    record = {
        "version": 1,
        "login_salt": login_salt.hex(),
        "password_hash": _scrypt(password, login_salt).hex(),
        "key_salt": key_salt.hex(),
        "progress": {"conversations": {}, "completed": {}},
        "api_keys": "",
        "settings": {},
    }
    _write_record(username, record, directory, create=True)
    return _scrypt(password, key_salt)


def sign_in(username: str, password: str, directory: Path | None = None) -> bytes:
    """Check the password; return the session's key-encryption secret."""
    username = normalize_username(username)
    record = _read_record(username, directory)
    if record is None:
        raise AccountError("wrong_login")
    expected = bytes.fromhex(record["password_hash"])
    if not hmac.compare_digest(_scrypt(password or "", bytes.fromhex(record["login_salt"])), expected):
        raise AccountError("wrong_login")
    return _scrypt(password, bytes.fromhex(record["key_salt"]))


# ── load / save ─────────────────────────────────────────────────────────────

def _trim(progress: dict) -> dict:
    return {**progress, "conversations": {
        cid: {field: conversation.get(field, [])[-MAX_MESSAGES_PER_CHAT:]
              for field in ("display", "history")}
        for cid, conversation in progress.get("conversations", {}).items()}}


def load(username: str, secret: bytes, directory: Path | None = None) -> tuple[dict, dict, dict]:
    """Return (progress, api_keys, settings). Damaged parts are reset, never fatal."""
    record = _read_record(normalize_username(username), directory) or {}
    try:
        progress = progress_store.decode_progress(json.dumps(
            {"version": 1, "progress": record.get("progress") or {}}, ensure_ascii=False))
    except (ValueError, TypeError):
        progress = {}
    progress.setdefault("conversations", {})
    progress.setdefault("completed", {})
    keys = {}
    if record.get("api_keys"):
        try:
            keys = json.loads(_fernet(secret).decrypt(record["api_keys"].encode()).decode("utf-8"))
            keys = {k: v for k, v in keys.items() if k in KEY_FIELDS and isinstance(v, str)}
        except Exception:
            keys = {}
    settings = record.get("settings") or {}
    return progress, keys, {"remember_api_keys": bool(settings.get("remember_api_keys", True))}


def save(username: str, secret: bytes, progress: dict, api_keys: dict, settings: dict,
         directory: Path | None = None) -> None:
    username = normalize_username(username)
    record = _read_record(username, directory)
    if record is None:
        raise AccountError("wrong_login")
    progress = _trim(progress)
    # Drop the oldest chats if a student's data grows very large.
    while (len(json.dumps(progress, ensure_ascii=False).encode("utf-8")) > MAX_PAYLOAD_BYTES
           and progress["conversations"]):
        progress["conversations"].pop(next(iter(progress["conversations"])))
    keys = {k: v for k, v in api_keys.items() if k in KEY_FIELDS and v}
    record.update(
        progress=progress,
        api_keys=_fernet(secret).encrypt(json.dumps(keys).encode("utf-8")).decode() if keys else "",
        settings={"remember_api_keys": bool(settings.get("remember_api_keys", True))},
    )
    _write_record(username, record, directory)
