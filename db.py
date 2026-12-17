import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.auth_service import ROLE_PERMISSIONS, hash_password

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "icu_guard.db"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session():
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _column_exists(conn: sqlite3.Connection, table: str, col: str) -> bool:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r["name"] == col for r in rows)


def init_db() -> None:
    with db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                input_type TEXT NOT NULL,
                source_filename TEXT,
                original_file TEXT,
                annotated_file TEXT,
                image_width INTEGER,
                image_height INTEGER,
                detection_count INTEGER NOT NULL DEFAULT 0,
                class_counts_json TEXT NOT NULL DEFAULT '{}',
                predictions_json TEXT NOT NULL DEFAULT '[]',
                frame_summaries_json TEXT NOT NULL DEFAULT '[]',
                raw_response_json TEXT,
                duration_ms INTEGER,
                status TEXT NOT NULL DEFAULT 'success',
                error_message TEXT,
                workflow_id TEXT,
                patient_id TEXT,
                bed_id TEXT
            );

            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                frame_index INTEGER NOT NULL DEFAULT 0,
                timestamp_sec REAL NOT NULL DEFAULT 0.0,
                class_name TEXT NOT NULL,
                class_id INTEGER,
                confidence REAL NOT NULL,
                x REAL NOT NULL,
                y REAL NOT NULL,
                width REAL NOT NULL,
                height REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                detection_id TEXT,
                parent_id TEXT,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS roles (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                description TEXT,
                permissions_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT,
                phone TEXT,
                role TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1,
                notify_in_app INTEGER NOT NULL DEFAULT 1,
                notify_browser INTEGER NOT NULL DEFAULT 1,
                notify_sound INTEGER NOT NULL DEFAULT 1,
                notify_priorities_json TEXT NOT NULL DEFAULT '["critical","high","medium","verification"]',
                external_channels_json TEXT NOT NULL DEFAULT '{"sms":{"configured":false},"whatsapp":{"configured":false},"email":{"configured":false}}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS icu_beds (
                id TEXT PRIMARY KEY,
                room_number TEXT NOT NULL,
                bed_number TEXT NOT NULL UNIQUE,
                ward TEXT NOT NULL DEFAULT 'ICU-A',
                is_occupied INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY,
                patient_code TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                bed_id TEXT,
                room_number TEXT,
                bed_number TEXT,
                assigned_doctor_id TEXT,
                assigned_nurse_id TEXT,
                assigned_caretaker_id TEXT,
                monitoring_status TEXT NOT NULL DEFAULT 'active',
                configured_mask_type TEXT NOT NULL DEFAULT 'Oxygen Mask',
                latest_analysis_id TEXT,
                latest_condition TEXT,
                latest_analysis_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (bed_id) REFERENCES icu_beds(id) ON DELETE SET NULL,
                FOREIGN KEY (assigned_doctor_id) REFERENCES users(id) ON DELETE SET NULL,
                FOREIGN KEY (assigned_nurse_id) REFERENCES users(id) ON DELETE SET NULL,
                FOREIGN KEY (assigned_caretaker_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS staff_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                patient_id TEXT,
                bed_id TEXT,
                role_on_bed TEXT NOT NULL,
                assigned_by TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE,
                FOREIGN KEY (bed_id) REFERENCES icu_beds(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alert_routing_rules (
                id TEXT PRIMARY KEY,
                priority TEXT NOT NULL UNIQUE,
                notify_doctor INTEGER NOT NULL DEFAULT 0,
                notify_nurse INTEGER NOT NULL DEFAULT 1,
                notify_caretaker INTEGER NOT NULL DEFAULT 0,
                escalation_minutes INTEGER NOT NULL DEFAULT 5,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id TEXT PRIMARY KEY,
                analysis_id TEXT,
                patient_id TEXT,
                bed_number TEXT,
                room_number TEXT,
                condition TEXT NOT NULL,
                raw_class TEXT,
                confidence REAL NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                assigned_staff_id TEXT,
                assigned_doctor_id TEXT,
                assigned_nurse_id TEXT,
                assigned_caretaker_id TEXT,
                evidence_url TEXT,
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                escalated INTEGER NOT NULL DEFAULT 0,
                escalated_at TEXT,
                resolved_by TEXT,
                resolved_at TEXT,
                resolution_note TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE SET NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE SET NULL,
                FOREIGN KEY (assigned_staff_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS notifications (
                id TEXT PRIMARY KEY,
                alert_id TEXT NOT NULL,
                recipient_user_id TEXT NOT NULL,
                recipient_role TEXT NOT NULL,
                priority TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                read_at TEXT,
                is_acknowledged INTEGER NOT NULL DEFAULT 0,
                acknowledged_at TEXT,
                delivery_channel TEXT NOT NULL DEFAULT 'in_app_ws',
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE,
                FOREIGN KEY (recipient_user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alert_acknowledgements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                user_name TEXT NOT NULL,
                user_role TEXT NOT NULL,
                action TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS alert_action_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                actor_user_id TEXT,
                actor_name TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action_type TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS staff_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT NOT NULL,
                author_user_id TEXT NOT NULL,
                author_name TEXT NOT NULL,
                author_role TEXT NOT NULL,
                note_type TEXT NOT NULL DEFAULT 'general',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_analyses_input_type ON analyses(input_type);
            CREATE INDEX IF NOT EXISTS idx_detections_analysis_id ON detections(analysis_id);
            CREATE INDEX IF NOT EXISTS idx_detections_class_name ON detections(class_name);
            CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
            CREATE INDEX IF NOT EXISTS idx_alerts_priority ON alerts(priority);
            CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications(recipient_user_id, is_read);
            """
        )

        # Safe migrations for pre-existing databases
        if not _column_exists(conn, "analyses", "patient_id"):
            conn.execute("ALTER TABLE analyses ADD COLUMN patient_id TEXT")
        if not _column_exists(conn, "analyses", "bed_id"):
            conn.execute("ALTER TABLE analyses ADD COLUMN bed_id TEXT")

        _seed_defaults(conn)


def _seed_defaults(conn: sqlite3.Connection) -> None:
    ts = now_iso()

    # Seed roles
    role_descriptions = {
        "admin": "Hospital system administrator — manages staff, routing rules, beds, and patient registration.",
        "doctor": "ICU Attending Physician — receives critical & high alerts, adds clinical review notes, marks reviewed/resolved.",
        "nurse": "ICU Bedside Nurse — receives critical, high & medium alerts, updates bedside response and corrective actions.",
        "caretaker": "ICU Clinical Caretaker — receives assigned low/medium care notifications and assistance tasks.",
    }
    for role_name, perms in ROLE_PERMISSIONS.items():
        conn.execute(
            """
            INSERT OR IGNORE INTO roles (id, name, description, permissions_json)
            VALUES (?, ?, ?, ?)
            """,
            (f"role_{role_name}", role_name, role_descriptions[role_name], json.dumps(perms)),
        )

    # Seed default staff accounts ONLY when users table is completely empty
    user_count = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"]
    if user_count == 0:
        default_users = [
            (
                "user_admin",
                "admin",
                "ICU Command Administrator",
                "admin@icuguard.local",
                "",
                "admin",
                "Admin@123",
                ["critical", "high", "medium", "verification"],
            ),
            (
                "user_doctor",
                "dr.sharma",
                "Dr. A. Sharma, MD (Intensivist)",
                "sharma@icuguard.local",
                "",
                "doctor",
                "Doctor@123",
                ["critical", "high"],
            ),
            (
                "user_nurse",
                "nurse.priya",
                "Priya Nair, RN (ICU Charge Nurse)",
                "priya@icuguard.local",
                "",
                "nurse",
                "Nurse@123",
                ["critical", "high", "medium", "verification"],
            ),
            (
                "user_caretaker",
                "care.ravi",
                "Ravi Kumar (ICU Caretaker)",
                "ravi@icuguard.local",
                "",
                "caretaker",
                "Care@123",
                ["medium", "verification"],
            ),
        ]
        for uid, uname, fname, email, phone, role, pw, prios in default_users:
            conn.execute(
                """
                INSERT INTO users (
                    id, username, full_name, email, phone, role, password_hash,
                    is_active, notify_in_app, notify_browser, notify_sound,
                    notify_priorities_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 1, 1, 1, ?, ?, ?)
                """,
                (uid, uname, fname, email, phone, role, hash_password(pw), json.dumps(prios), ts, ts),
            )

    # Seed default routing rules if empty
    rule_count = conn.execute("SELECT COUNT(*) AS cnt FROM alert_routing_rules").fetchone()["cnt"]
    if rule_count == 0:
        rules = [
            ("rule_critical", "critical", 1, 1, 0, 5),
            ("rule_high", "high", 1, 1, 0, 10),
            ("rule_medium", "medium", 0, 1, 1, 15),
            ("rule_verification", "verification", 0, 1, 1, 15),
        ]
        for rid, prio, doc, nurse, care, esc in rules:
            conn.execute(
                """
                INSERT INTO alert_routing_rules (
                    id, priority, notify_doctor, notify_nurse, notify_caretaker, escalation_minutes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, prio, doc, nurse, care, esc, ts),
            )


# ---------------- User & Staff Helpers ----------------

def _serialize_user(row: sqlite3.Row) -> Dict[str, Any]:
    role = row["role"]
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "phone": row["phone"],
        "role": role,
        "permissions": ROLE_PERMISSIONS.get(role, []),
        "is_active": bool(row["is_active"]),
        "notify_in_app": bool(row["notify_in_app"]),
        "notify_browser": bool(row["notify_browser"]),
        "notify_sound": bool(row["notify_sound"]),
        "notify_priorities": json.loads(row["notify_priorities_json"] or "[]"),
        "external_channels": json.loads(row["external_channels_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
        if not row:
            return None
        data = _serialize_user(row)
        data["password_hash"] = row["password_hash"]
        return data


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return None
        return _serialize_user(row)


def list_users(role: Optional[str] = None, active_only: bool = False) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if role and role != "all":
        clauses.append("role = ?")
        params.append(role)
    if active_only:
        clauses.append("is_active = 1")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db_session() as conn:
        rows = conn.execute(f"SELECT * FROM users {where} ORDER BY role, full_name", params).fetchall()
    return [_serialize_user(r) for r in rows]


def create_user(
    *,
    username: str,
    full_name: str,
    role: str,
    password: str,
    email: Optional[str] = None,
    phone: Optional[str] = None,
    notify_in_app: bool = True,
    notify_browser: bool = True,
    notify_sound: bool = True,
    notify_priorities: Optional[List[str]] = None,
) -> Dict[str, Any]:
    uid = f"user_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    default_prios = {
        "admin": ["critical", "high", "medium", "verification"],
        "doctor": ["critical", "high"],
        "nurse": ["critical", "high", "medium", "verification"],
        "caretaker": ["medium", "verification"],
    }.get(role, ["medium"])
    prios = notify_priorities if notify_priorities is not None else default_prios
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO users (
                id, username, full_name, email, phone, role, password_hash,
                is_active, notify_in_app, notify_browser, notify_sound,
                notify_priorities_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                username.strip(),
                full_name.strip(),
                (email or "").strip(),
                (phone or "").strip(),
                role,
                hash_password(password),
                int(notify_in_app),
                int(notify_browser),
                int(notify_sound),
                json.dumps(prios),
                ts,
                ts,
            ),
        )
    return get_user_by_id(uid)  # type: ignore[return-value]


def update_user(
    user_id: str,
    *,
    full_name: Optional[str] = None,
    email: Optional[str] = None,
    phone: Optional[str] = None,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
    notify_in_app: Optional[bool] = None,
    notify_browser: Optional[bool] = None,
    notify_sound: Optional[bool] = None,
    notify_priorities: Optional[List[str]] = None,
    password: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    updates: List[str] = ["updated_at = ?"]
    params: List[Any] = [now_iso()]
    if full_name is not None:
        updates.append("full_name = ?")
        params.append(full_name.strip())
    if email is not None:
        updates.append("email = ?")
        params.append(email.strip())
    if phone is not None:
        updates.append("phone = ?")
        params.append(phone.strip())
    if role is not None:
        updates.append("role = ?")
        params.append(role)
    if is_active is not None:
        updates.append("is_active = ?")
        params.append(int(is_active))
    if notify_in_app is not None:
        updates.append("notify_in_app = ?")
        params.append(int(notify_in_app))
    if notify_browser is not None:
        updates.append("notify_browser = ?")
        params.append(int(notify_browser))
    if notify_sound is not None:
        updates.append("notify_sound = ?")
        params.append(int(notify_sound))
    if notify_priorities is not None:
        updates.append("notify_priorities_json = ?")
        params.append(json.dumps(notify_priorities))
    if password:
        updates.append("password_hash = ?")
        params.append(hash_password(password))

    params.append(user_id)
    with db_session() as conn:
        conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
    return get_user_by_id(user_id)


# ---------------- Beds & Patients ----------------

def list_beds() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT b.*, p.id AS patient_id, p.patient_code, p.display_name
            FROM icu_beds b
            LEFT JOIN patients p ON p.bed_id = b.id AND p.monitoring_status != 'discharged'
            ORDER BY b.room_number, b.bed_number
            """
        ).fetchall()
    return [dict(r) for r in rows]


def create_bed(*, room_number: str, bed_number: str, ward: str = "ICU-A") -> Dict[str, Any]:
    bid = f"bed_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            "INSERT INTO icu_beds (id, room_number, bed_number, ward, is_occupied, created_at) VALUES (?, ?, ?, ?, 0, ?)",
            (bid, room_number.strip(), bed_number.strip(), ward.strip(), ts),
        )
        row = conn.execute("SELECT * FROM icu_beds WHERE id = ?", (bid,)).fetchone()
    return dict(row)


def _serialize_patient(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def list_patients(assigned_user: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT p.*,
                   doc.full_name AS assigned_doctor_name,
                   nur.full_name AS assigned_nurse_name,
                   care.full_name AS assigned_caretaker_name,
                   (
                     SELECT a.id FROM alerts a
                     WHERE a.patient_id = p.id
                     ORDER BY a.created_at DESC LIMIT 1
                   ) AS recent_alert_id,
                   (
                     SELECT a.priority FROM alerts a
                     WHERE a.patient_id = p.id
                     ORDER BY a.created_at DESC LIMIT 1
                   ) AS recent_alert_priority,
                   (
                     SELECT a.status FROM alerts a
                     WHERE a.patient_id = p.id
                     ORDER BY a.created_at DESC LIMIT 1
                   ) AS recent_alert_status
            FROM patients p
            LEFT JOIN users doc ON doc.id = p.assigned_doctor_id
            LEFT JOIN users nur ON nur.id = p.assigned_nurse_id
            LEFT JOIN users care ON care.id = p.assigned_caretaker_id
            ORDER BY p.created_at DESC
            """
        ).fetchall()
    items = [_serialize_patient(r) for r in rows]
    if assigned_user and assigned_user["role"] == "caretaker":
        items = [p for p in items if p.get("assigned_caretaker_id") == assigned_user["id"]]
    return items


def get_patient_by_id(patient_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT p.*,
                   doc.full_name AS assigned_doctor_name,
                   nur.full_name AS assigned_nurse_name,
                   care.full_name AS assigned_caretaker_name
            FROM patients p
            LEFT JOIN users doc ON doc.id = p.assigned_doctor_id
            LEFT JOIN users nur ON nur.id = p.assigned_nurse_id
            LEFT JOIN users care ON care.id = p.assigned_caretaker_id
            WHERE p.id = ?
            """,
            (patient_id,),
        ).fetchone()
        return _serialize_patient(row) if row else None


def create_patient(
    *,
    patient_code: str,
    display_name: str,
    bed_id: Optional[str] = None,
    room_number: Optional[str] = None,
    bed_number: Optional[str] = None,
    assigned_doctor_id: Optional[str] = None,
    assigned_nurse_id: Optional[str] = None,
    assigned_caretaker_id: Optional[str] = None,
    monitoring_status: str = "active",
    configured_mask_type: str = "Oxygen Mask",
    actor_id: Optional[str] = None,
) -> Dict[str, Any]:
    pid = f"pat_{uuid.uuid4().hex[:10]}"
    ts = now_iso()
    with db_session() as conn:
        if bed_id:
            bed_row = conn.execute("SELECT * FROM icu_beds WHERE id = ?", (bed_id,)).fetchone()
            if bed_row:
                room_number = room_number or bed_row["room_number"]
                bed_number = bed_number or bed_row["bed_number"]
                conn.execute("UPDATE icu_beds SET is_occupied = 1 WHERE id = ?", (bed_id,))
        conn.execute(
            """
            INSERT INTO patients (
                id, patient_code, display_name, bed_id, room_number, bed_number,
                assigned_doctor_id, assigned_nurse_id, assigned_caretaker_id,
                monitoring_status, configured_mask_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                patient_code.strip(),
                display_name.strip(),
                bed_id or None,
                (room_number or "").strip() or None,
                (bed_number or "").strip() or None,
                assigned_doctor_id or None,
                assigned_nurse_id or None,
                assigned_caretaker_id or None,
                monitoring_status,
                configured_mask_type,
                ts,
                ts,
            ),
        )
        _sync_patient_assignments(
            conn, pid, bed_id, assigned_doctor_id, assigned_nurse_id, assigned_caretaker_id, actor_id
        )
    return get_patient_by_id(pid)  # type: ignore[return-value]


def update_patient(
    patient_id: str,
    *,
    display_name: Optional[str] = None,
    bed_id: Optional[str] = None,
    room_number: Optional[str] = None,
    bed_number: Optional[str] = None,
    assigned_doctor_id: Optional[str] = None,
    assigned_nurse_id: Optional[str] = None,
    assigned_caretaker_id: Optional[str] = None,
    monitoring_status: Optional[str] = None,
    configured_mask_type: Optional[str] = None,
    actor_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if not existing:
            return None
        new_bed_id = bed_id if bed_id is not None else existing["bed_id"]
        new_room = room_number if room_number is not None else existing["room_number"]
        new_bed_num = bed_number if bed_number is not None else existing["bed_number"]
        if bed_id:
            b = conn.execute("SELECT * FROM icu_beds WHERE id = ?", (bed_id,)).fetchone()
            if b:
                new_room = b["room_number"]
                new_bed_num = b["bed_number"]
                conn.execute("UPDATE icu_beds SET is_occupied = 1 WHERE id = ?", (bed_id,))

        doc_id = assigned_doctor_id if assigned_doctor_id is not None else existing["assigned_doctor_id"]
        nur_id = assigned_nurse_id if assigned_nurse_id is not None else existing["assigned_nurse_id"]
        care_id = assigned_caretaker_id if assigned_caretaker_id is not None else existing["assigned_caretaker_id"]

        conn.execute(
            """
            UPDATE patients SET
                display_name = ?, bed_id = ?, room_number = ?, bed_number = ?,
                assigned_doctor_id = ?, assigned_nurse_id = ?, assigned_caretaker_id = ?,
                monitoring_status = ?, configured_mask_type = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                display_name.strip() if display_name is not None else existing["display_name"],
                new_bed_id or None,
                new_room,
                new_bed_num,
                doc_id or None,
                nur_id or None,
                care_id or None,
                monitoring_status or existing["monitoring_status"],
                configured_mask_type or existing["configured_mask_type"],
                ts,
                patient_id,
            ),
        )
        _sync_patient_assignments(conn, patient_id, new_bed_id, doc_id, nur_id, care_id, actor_id)
    return get_patient_by_id(patient_id)


def _sync_patient_assignments(
    conn: sqlite3.Connection,
    patient_id: str,
    bed_id: Optional[str],
    doc_id: Optional[str],
    nur_id: Optional[str],
    care_id: Optional[str],
    actor_id: Optional[str],
) -> None:
    conn.execute("DELETE FROM staff_assignments WHERE patient_id = ?", (patient_id,))
    ts = now_iso()
    for uid, role_label in ((doc_id, "doctor"), (nur_id, "nurse"), (care_id, "caretaker")):
        if uid:
            conn.execute(
                """
                INSERT INTO staff_assignments (user_id, patient_id, bed_id, role_on_bed, assigned_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uid, patient_id, bed_id, role_label, actor_id, ts),
            )


def update_patient_latest_inference(
    patient_id: str,
    *,
    analysis_id: str,
    condition: str,
    analyzed_at: str,
) -> None:
    with db_session() as conn:
        conn.execute(
            """
            UPDATE patients
            SET latest_analysis_id = ?, latest_condition = ?, latest_analysis_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (analysis_id, condition, analyzed_at, now_iso(), patient_id),
        )


# ---------------- Analyses & Stats (Preserved + Enhanced) ----------------

def save_analysis(
    *,
    analysis_id: str,
    input_type: str,
    source_filename: Optional[str],
    original_file: Optional[str],
    annotated_file: Optional[str],
    image_width: Optional[int],
    image_height: Optional[int],
    detection_count: int,
    class_counts: Dict[str, int],
    predictions: List[Dict[str, Any]],
    frame_summaries: Optional[List[Dict[str, Any]]],
    raw_response: Any,
    duration_ms: Optional[int],
    status: str = "success",
    error_message: Optional[str] = None,
    workflow_id: Optional[str] = None,
    patient_id: Optional[str] = None,
    bed_id: Optional[str] = None,
) -> Dict[str, Any]:
    created_at = now_iso()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, created_at, input_type, source_filename, original_file, annotated_file,
                image_width, image_height, detection_count, class_counts_json,
                predictions_json, frame_summaries_json, raw_response_json,
                duration_ms, status, error_message, workflow_id, patient_id, bed_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                created_at,
                input_type,
                source_filename,
                original_file,
                annotated_file,
                image_width,
                image_height,
                detection_count,
                json.dumps(class_counts),
                json.dumps(predictions),
                json.dumps(frame_summaries or []),
                json.dumps(raw_response) if raw_response is not None else None,
                duration_ms,
                status,
                error_message,
                workflow_id,
                patient_id,
                bed_id,
            ),
        )

        if status == "success" and predictions:
            rows = []
            for pred in predictions:
                rows.append(
                    (
                        analysis_id,
                        created_at,
                        int(pred.get("frame_index", 0)),
                        float(pred.get("timestamp_sec", 0.0)),
                        str(pred.get("class", "unknown")),
                        pred.get("class_id"),
                        float(pred.get("confidence", 0.0)),
                        float(pred.get("x", 0.0)),
                        float(pred.get("y", 0.0)),
                        float(pred.get("width", 0.0)),
                        float(pred.get("height", 0.0)),
                        float(pred.get("x1", 0.0)),
                        float(pred.get("y1", 0.0)),
                        float(pred.get("x2", 0.0)),
                        float(pred.get("y2", 0.0)),
                        pred.get("detection_id"),
                        pred.get("parent_id"),
                    )
                )
            conn.executemany(
                """
                INSERT INTO detections (
                    analysis_id, created_at, frame_index, timestamp_sec,
                    class_name, class_id, confidence,
                    x, y, width, height, x1, y1, x2, y2,
                    detection_id, parent_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    return get_analysis_by_id(analysis_id)  # type: ignore[return-value]


def _serialize_analysis_row(row: sqlite3.Row) -> Dict[str, Any]:
    original_file = row["original_file"]
    annotated_file = row["annotated_file"]
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "input_type": row["input_type"],
        "source_filename": row["source_filename"],
        "original_file": original_file,
        "annotated_file": annotated_file,
        "original_url": f"/api/results/{original_file}" if original_file else None,
        "annotated_url": f"/api/results/{annotated_file}" if annotated_file else None,
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "detection_count": row["detection_count"],
        "class_counts": json.loads(row["class_counts_json"] or "{}"),
        "predictions": json.loads(row["predictions_json"] or "[]"),
        "frame_summaries": json.loads(row["frame_summaries_json"] or "[]"),
        "duration_ms": row["duration_ms"],
        "status": row["status"],
        "error_message": row["error_message"],
        "workflow_id": row["workflow_id"],
        "patient_id": row["patient_id"] if "patient_id" in row.keys() else None,
        "bed_id": row["bed_id"] if "bed_id" in row.keys() else None,
    }


def get_analysis_by_id(analysis_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            return None
        return _serialize_analysis_row(row)


def list_history(
    *,
    search: Optional[str] = None,
    input_type: Optional[str] = None,
    class_filter: Optional[str] = None,
    status_filter: Optional[str] = "success",
    limit: int = 100,
    offset: int = 0,
) -> Dict[str, Any]:
    where_clauses: List[str] = []
    params: List[Any] = []

    if status_filter and status_filter != "all":
        where_clauses.append("status = ?")
        params.append(status_filter)

    if input_type and input_type != "all":
        where_clauses.append("input_type = ?")
        params.append(input_type)

    if search:
        term = f"%{search.strip()}%"
        where_clauses.append("(source_filename LIKE ? OR class_counts_json LIKE ? OR id LIKE ?)")
        params.extend([term, term, term])

    if class_filter and class_filter != "all":
        where_clauses.append("class_counts_json LIKE ?")
        params.append(f'%"{class_filter}"%')

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with db_session() as conn:
        total_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM analyses {where_sql}", params).fetchone()
        rows = conn.execute(
            f"""
            SELECT * FROM analyses
            {where_sql}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

    return {
        "total": int(total_row["cnt"]) if total_row else 0,
        "items": [_serialize_analysis_row(r) for r in rows],
    }


def classify_mask_condition(class_name: str) -> Optional[str]:
    norm = class_name.strip().lower().replace("-", "_").replace(" ", "_")
    if any(k in norm for k in ("correct", "proper", "intact", "normal_mask", "mask_on")):
        return "correct"
    if any(k in norm for k in ("partial", "half", "uncovered_nose", "uncovered_mouth")):
        return "partially_covered"
    if any(k in norm for k in ("displaced", "misaligned", "shifted", "slip", "malposition")):
        return "displaced"
    if any(k in norm for k in ("removed", "no_mask", "missing_mask", "absent", "mask_off")):
        return "removed"
    if any(k in norm for k in ("uncertain", "unknown", "ambiguous", "occluded")):
        return "uncertain"
    return None


def get_dashboard_stats() -> Dict[str, Any]:
    with db_session() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                SUM(CASE WHEN input_type = 'image' THEN 1 ELSE 0 END) AS total_images,
                SUM(CASE WHEN input_type = 'video' THEN 1 ELSE 0 END) AS total_videos,
                SUM(CASE WHEN input_type = 'frame' THEN 1 ELSE 0 END) AS total_frames,
                COALESCE(SUM(detection_count), 0) AS total_objects
            FROM analyses
            WHERE status = 'success'
            """
        ).fetchone()

        det_rows = conn.execute(
            """
            SELECT class_name, COUNT(*) AS count,
                   AVG(confidence) AS avg_confidence,
                   MIN(confidence) AS min_confidence,
                   MAX(confidence) AS max_confidence
            FROM detections
            GROUP BY class_name
            ORDER BY count DESC
            """
        ).fetchall()

        daily_rows = conn.execute(
            """
            SELECT substr(created_at, 1, 10) AS date,
                   COUNT(*) AS analyses,
                   COALESCE(SUM(detection_count), 0) AS detections
            FROM analyses
            WHERE status = 'success'
            GROUP BY substr(created_at, 1, 10)
            ORDER BY date ASC
            LIMIT 30
            """
        ).fetchall()

        recent_rows = conn.execute(
            """
            SELECT * FROM analyses
            WHERE status = 'success'
            ORDER BY created_at DESC
            LIMIT 8
            """
        ).fetchall()

        conf_summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_detections,
                AVG(confidence) AS avg_confidence,
                MIN(confidence) AS min_confidence,
                MAX(confidence) AS max_confidence
            FROM detections
            """
        ).fetchone()

        pat_count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM patients WHERE monitoring_status = 'active'"
        ).fetchone()

        alert_counts_row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status != 'resolved' THEN 1 ELSE 0 END) AS active_alerts,
                SUM(CASE WHEN priority = 'critical' AND acknowledged_at IS NULL AND status != 'resolved' THEN 1 ELSE 0 END) AS unack_critical
            FROM alerts
            """
        ).fetchone()

        patient_rows = conn.execute(
            """
            SELECT p.id, p.patient_code, p.display_name, p.room_number, p.bed_number,
                   p.configured_mask_type, p.latest_condition, p.latest_analysis_at, p.monitoring_status,
                   doc.full_name AS assigned_doctor,
                   nur.full_name AS assigned_nurse,
                   care.full_name AS assigned_caretaker,
                   (
                     SELECT a.id FROM alerts a
                     WHERE a.patient_id = p.id AND a.status != 'resolved'
                     ORDER BY CASE a.priority
                       WHEN 'critical' THEN 1
                       WHEN 'high' THEN 2
                       WHEN 'medium' THEN 3
                       ELSE 4 END, a.created_at DESC
                     LIMIT 1
                   ) AS active_alert_id,
                   (
                     SELECT a.priority FROM alerts a
                     WHERE a.patient_id = p.id AND a.status != 'resolved'
                     ORDER BY CASE a.priority
                       WHEN 'critical' THEN 1
                       WHEN 'high' THEN 2
                       WHEN 'medium' THEN 3
                       ELSE 4 END, a.created_at DESC
                     LIMIT 1
                   ) AS active_alert_priority,
                   (
                     SELECT a.status FROM alerts a
                     WHERE a.patient_id = p.id AND a.status != 'resolved'
                     ORDER BY a.created_at DESC LIMIT 1
                   ) AS active_alert_status,
                   (
                     SELECT a.acknowledged_at FROM alerts a
                     WHERE a.patient_id = p.id AND a.status != 'resolved'
                     ORDER BY a.created_at DESC LIMIT 1
                   ) AS active_alert_acknowledged_at
            FROM patients p
            LEFT JOIN users doc ON doc.id = p.assigned_doctor_id
            LEFT JOIN users nur ON nur.id = p.assigned_nurse_id
            LEFT JOIN users care ON care.id = p.assigned_caretaker_id
            ORDER BY p.room_number, p.bed_number, p.patient_code
            """
        ).fetchall()

        active_alert_rows = conn.execute(
            """
            SELECT a.*, p.patient_code, p.display_name AS patient_name,
                   ack.full_name AS acknowledged_by_name
            FROM alerts a
            LEFT JOIN patients p ON p.id = a.patient_id
            LEFT JOIN users ack ON ack.id = a.acknowledged_by
            WHERE a.status != 'resolved'
            ORDER BY CASE a.priority
              WHEN 'critical' THEN 1
              WHEN 'high' THEN 2
              WHEN 'medium' THEN 3
              ELSE 4 END, a.created_at DESC
            LIMIT 8
            """
        ).fetchall()

    mask_buckets = {
        "correct": 0,
        "displaced": 0,
        "partially_covered": 0,
        "removed": 0,
        "uncertain": 0,
    }
    class_distribution: List[Dict[str, Any]] = []

    for r in det_rows:
        cname = r["class_name"]
        cnt = int(r["count"])
        bucket = classify_mask_condition(cname)
        if bucket:
            mask_buckets[bucket] += cnt
        class_distribution.append(
            {
                "class_name": cname,
                "count": cnt,
                "avg_confidence": round(float(r["avg_confidence"] or 0.0), 4),
                "min_confidence": round(float(r["min_confidence"] or 0.0), 4),
                "max_confidence": round(float(r["max_confidence"] or 0.0), 4),
            }
        )

    return {
        "total_monitored_patients": int(pat_count_row["cnt"] or 0) if pat_count_row else 0,
        "total_analyses": int(totals["total_analyses"] or 0),
        "total_images": int(totals["total_images"] or 0),
        "total_videos": int(totals["total_videos"] or 0),
        "total_frames": int(totals["total_frames"] or 0),
        "total_objects_detected": int(totals["total_objects"] or 0),
        "active_alerts": int(alert_counts_row["active_alerts"] or 0) if alert_counts_row else 0,
        "unacknowledged_critical_alerts": int(alert_counts_row["unack_critical"] or 0)
        if alert_counts_row
        else 0,
        "mask_status_counts": mask_buckets,
        "class_distribution": class_distribution,
        "confidence_summary": {
            "total_detections": int(conf_summary["total_detections"] or 0),
            "avg_confidence": round(float(conf_summary["avg_confidence"]), 4)
            if conf_summary["avg_confidence"] is not None
            else None,
            "min_confidence": round(float(conf_summary["min_confidence"]), 4)
            if conf_summary["min_confidence"] is not None
            else None,
            "max_confidence": round(float(conf_summary["max_confidence"]), 4)
            if conf_summary["max_confidence"] is not None
            else None,
        },
        "daily_counts": [
            {
                "date": r["date"],
                "analyses": int(r["analyses"]),
                "detections": int(r["detections"]),
            }
            for r in daily_rows
        ],
        "patient_monitoring_rows": [dict(r) for r in patient_rows],
        "active_alert_panel": [dict(r) for r in active_alert_rows],
        "recent_activity": [_serialize_analysis_row(r) for r in recent_rows],
    }
