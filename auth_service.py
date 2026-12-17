import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, List, Optional

from fastapi import Depends, HTTPException, Request

ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "admin": [
        "view_dashboard",
        "run_analysis",
        "view_alerts",
        "acknowledge_alert",
        "assign_alert",
        "add_alert_note",
        "resolve_alert",
        "manage_staff",
        "manage_patients",
        "manage_routing",
        "view_history",
        "view_analytics",
        "view_model_info",
    ],
    "doctor": [
        "view_dashboard",
        "run_analysis",
        "view_alerts",
        "acknowledge_alert",
        "add_alert_note",
        "review_alert",
        "resolve_alert",
        "view_patients",
        "view_history",
        "view_analytics",
        "view_model_info",
    ],
    "nurse": [
        "view_dashboard",
        "run_analysis",
        "view_alerts",
        "acknowledge_alert",
        "add_alert_note",
        "update_bedside_status",
        "resolve_alert",
        "view_patients",
        "view_history",
        "view_analytics",
        "view_model_info",
    ],
    "caretaker": [
        "view_dashboard",
        "view_alerts",
        "acknowledge_alert",
        "add_alert_note",
        "complete_care_task",
        "view_patients",
    ],
}


def _get_signing_secret() -> bytes:
    secret = os.getenv("AUTH_SECRET_KEY") or os.getenv("ROBOFLOW_API_KEY") or "icu-guard-local-signing-key"
    return hashlib.sha256(secret.encode("utf-8")).digest()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256$120000${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iter_str, salt, digest_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
        return hmac.compare_digest(dk.hex(), digest_hex)
    except Exception:
        return False


def create_access_token(user: Dict[str, Any], ttl_seconds: int = 86400) -> str:
    payload = {
        "sub": user["id"],
        "username": user["username"],
        "role": user["role"],
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_signing_secret(), b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64_payload}.{b64_sig}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        b64_payload, b64_sig = parts
        expected_sig = hmac.new(
            _get_signing_secret(), b64_payload.encode("ascii"), hashlib.sha256
        ).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(b64_sig, expected_b64):
            return None
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def extract_bearer_token(request: Request) -> Optional[str]:
    auth = request.headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def get_current_user_optional(request: Request) -> Optional[Dict[str, Any]]:
    from database.db import get_user_by_id

    token = extract_bearer_token(request)
    if not token:
        return None
    payload = decode_access_token(token)
    if not payload:
        return None
    user = get_user_by_id(payload["sub"])
    if not user or not user["is_active"]:
        return None
    user["permissions"] = ROLE_PERMISSIONS.get(user["role"], [])
    return user


def require_auth(request: Request) -> Dict[str, Any]:
    user = get_current_user_optional(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def require_roles(*allowed_roles: str):
    def _dep(user: Dict[str, Any] = Depends(require_auth)) -> Dict[str, Any]:
        if user["role"] not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user['role']}' is not authorized for this action. Allowed: {', '.join(allowed_roles)}.",
            )
        return user

    return _dep
