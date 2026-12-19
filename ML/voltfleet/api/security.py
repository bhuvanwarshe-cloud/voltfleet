"""Role-based access control, API-key guard, request-ID middleware, and SQLite plan/idempotency store."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Set

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "admin": {"propose", "modify", "approve", "reject", "dispatch", "disrupt", "learn", "driver", "read"},
    "manager": {"propose", "modify", "approve", "reject", "dispatch", "learn", "read"},
    "dispatcher": {"propose", "modify", "disrupt", "read"},
    "driver": {"driver", "read"},
}


def authorize_request(request: Request, action: str) -> str:
    """Validate optional API key (when VOLTFLEET_REQUIRE_AUTH=true) and role-based permission."""
    require_auth = os.environ.get("VOLTFLEET_REQUIRE_AUTH", "false").lower() == "true"
    expected_key = os.environ.get("VOLTFLEET_API_KEY", "")
    if require_auth and expected_key:
        provided = request.headers.get("X-API-Key", "")
        if provided != expected_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    role = request.headers.get("X-Role", "admin").lower()
    if role not in ROLE_PERMISSIONS:
        raise HTTPException(status_code=403, detail=f"Unknown role '{role}'")
    if action not in ROLE_PERMISSIONS[role]:
        raise HTTPException(status_code=403, detail=f"Role '{role}' is not authorized for '{action}'")
    return role


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a unique X-Request-ID header to every response for structured traceability."""

    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response


class SQLitePlanPersistence:
    """Transactional SQLite persistence for plans and idempotent dispatch keys across server restarts."""

    def __init__(self, db_path: Path = Path("runs/api/voltfleet.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plans (
                    plan_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dispatch_idempotency (
                    idempotency_key TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )

    def save_plan(self, plan: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plans (plan_id, version, status, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    version=excluded.version,
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    payload_json=excluded.payload_json
                """,
                (
                    plan["plan_id"],
                    int(plan.get("version", 1)),
                    plan["status"],
                    plan.get("updated_at", datetime.now().isoformat()),
                    json.dumps(plan),
                ),
            )

    def load_plan(self, plan_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM plans WHERE plan_id = ?", (plan_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def get_idempotent_dispatch(self, key: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM dispatch_idempotency WHERE idempotency_key = ?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_idempotent_dispatch(self, key: str, plan_id: str, response: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO dispatch_idempotency (idempotency_key, plan_id, created_at, response_json)
                VALUES (?, ?, ?, ?)
                """,
                (key, plan_id, datetime.now().isoformat(), json.dumps(response)),
            )
