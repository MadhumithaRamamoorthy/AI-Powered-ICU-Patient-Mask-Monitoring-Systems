import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

from database.db import (
    classify_mask_condition,
    db_session,
    get_patient_by_id,
    now_iso,
    update_patient_latest_inference,
)
from services.ws_manager import ws_manager

CONDITION_TO_PRIORITY = {
    "partially_covered": "medium",
    "displaced": "high",
    "removed": "critical",
    "uncertain": "verification",
}

CONDITION_LABELS = {
    "correct": "Correct Mask Positioning",
    "partially_covered": "Partially Covered Mask",
    "displaced": "Displaced Oxygen Mask",
    "removed": "Removed Oxygen Mask",
    "uncertain": "Uncertain Mask Detection (Manual Verification Required)",
}


def get_external_channel_status() -> Dict[str, Any]:
    """
    Integration-ready architecture check for external channels.
    Never claims SMS, WhatsApp, or Email are active unless real provider credentials exist.
    """
    sms_ready = bool(
        os.getenv("TWILIO_ACCOUNT_SID")
        and os.getenv("TWILIO_AUTH_TOKEN")
        and os.getenv("TWILIO_SMS_FROM")
    )
    wa_ready = bool(
        os.getenv("TWILIO_ACCOUNT_SID")
        and os.getenv("TWILIO_AUTH_TOKEN")
        and os.getenv("TWILIO_WHATSAPP_FROM")
    )
    email_ready = bool(
        os.getenv("SMTP_HOST") and os.getenv("SMTP_USER") and os.getenv("SMTP_PASSWORD")
    )
    return {
        "in_app_websocket": {"configured": True, "status": "active"},
        "browser_notifications": {"configured": True, "status": "requires_user_permission"},
        "critical_audio_alert": {"configured": True, "status": "active_with_mute"},
        "sms": {
            "configured": sms_ready,
            "provider": "Twilio SMS Adapter",
            "status": "ready" if sms_ready else "not_configured",
        },
        "whatsapp": {
            "configured": wa_ready,
            "provider": "Twilio WhatsApp Adapter",
            "status": "ready" if wa_ready else "not_configured",
        },
        "email": {
            "configured": email_ready,
            "provider": "SMTP Adapter",
            "status": "ready" if email_ready else "not_configured",
        },
    }


def list_routing_rules() -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT * FROM alert_routing_rules
            ORDER BY CASE priority
              WHEN 'critical' THEN 1
              WHEN 'high' THEN 2
              WHEN 'medium' THEN 3
              ELSE 4 END
            """
        ).fetchall()
    return [
        {
            "id": r["id"],
            "priority": r["priority"],
            "notify_doctor": bool(r["notify_doctor"]),
            "notify_nurse": bool(r["notify_nurse"]),
            "notify_caretaker": bool(r["notify_caretaker"]),
            "escalation_minutes": int(r["escalation_minutes"]),
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def update_routing_rule(
    priority: str,
    *,
    notify_doctor: bool,
    notify_nurse: bool,
    notify_caretaker: bool,
    escalation_minutes: int,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        conn.execute(
            """
            UPDATE alert_routing_rules
            SET notify_doctor = ?, notify_nurse = ?, notify_caretaker = ?,
                escalation_minutes = ?, updated_at = ?
            WHERE priority = ?
            """,
            (
                int(notify_doctor),
                int(notify_nurse),
                int(notify_caretaker),
                max(1, int(escalation_minutes)),
                ts,
                priority,
            ),
        )
        row = conn.execute(
            "SELECT * FROM alert_routing_rules WHERE priority = ?", (priority,)
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "priority": row["priority"],
        "notify_doctor": bool(row["notify_doctor"]),
        "notify_nurse": bool(row["notify_nurse"]),
        "notify_caretaker": bool(row["notify_caretaker"]),
        "escalation_minutes": int(row["escalation_minutes"]),
        "updated_at": row["updated_at"],
    }


def _resolve_target_recipients(
    conn: sqlite3.Connection,
    *,
    priority: str,
    patient: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rule = conn.execute(
        "SELECT * FROM alert_routing_rules WHERE priority = ?", (priority,)
    ).fetchone()
    allowed_roles: Set[str] = {"admin"}
    if rule:
        if rule["notify_doctor"]:
            allowed_roles.add("doctor")
        if rule["notify_nurse"]:
            allowed_roles.add("nurse")
        if rule["notify_caretaker"]:
            allowed_roles.add("caretaker")
    else:
        if priority in ("critical", "high"):
            allowed_roles.update({"doctor", "nurse"})
        else:
            allowed_roles.update({"nurse", "caretaker"})

    user_rows = conn.execute("SELECT * FROM users WHERE is_active = 1").fetchall()
    assigned_ids = set()
    if patient:
        for key in ("assigned_doctor_id", "assigned_nurse_id", "assigned_caretaker_id"):
            if patient.get(key):
                assigned_ids.add(patient[key])

    recipients: List[Dict[str, Any]] = []
    for u in user_rows:
        role = u["role"]
        if role not in allowed_roles:
            continue
        if not u["notify_in_app"]:
            continue
        # Caretakers only receive assigned bed/patient tasks unless unassigned unit-wide verification
        if role == "caretaker" and assigned_ids and u["id"] not in assigned_ids:
            continue
        prefs = json.loads(u["notify_priorities_json"] or "[]")
        if role != "admin" and prefs and priority not in prefs:
            continue
        recipients.append(dict(u))
    return recipients


async def create_alert_and_dispatch(
    *,
    analysis_id: Optional[str],
    patient_id: Optional[str],
    condition: str,
    raw_class: str,
    confidence: float,
    evidence_url: Optional[str],
    actor_name: str = "YOLO26 Inference Engine",
    actor_role: str = "system",
    actor_user_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    priority = CONDITION_TO_PRIORITY.get(condition)
    if not priority:
        return None

    patient = get_patient_by_id(patient_id) if patient_id else None
    bed_number = patient.get("bed_number") if patient else None
    room_number = patient.get("room_number") if patient else None
    doc_id = patient.get("assigned_doctor_id") if patient else None
    nur_id = patient.get("assigned_nurse_id") if patient else None
    care_id = patient.get("assigned_caretaker_id") if patient else None

    primary_staff = nur_id or doc_id or care_id
    alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
    ts = now_iso()

    recipient_notifications: List[Dict[str, Any]] = []
    recipient_ids: Set[str] = set()

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO alerts (
                id, analysis_id, patient_id, bed_number, room_number,
                condition, raw_class, confidence, priority, status,
                assigned_staff_id, assigned_doctor_id, assigned_nurse_id, assigned_caretaker_id,
                evidence_url, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert_id,
                analysis_id,
                patient_id,
                bed_number,
                room_number,
                condition,
                raw_class,
                float(confidence),
                priority,
                primary_staff,
                doc_id,
                nur_id,
                care_id,
                evidence_url,
                ts,
                ts,
            ),
        )

        conn.execute(
            """
            INSERT INTO alert_action_history (
                alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at
            ) VALUES (?, ?, ?, ?, 'created', ?, ?)
            """,
            (
                alert_id,
                actor_user_id,
                actor_name,
                actor_role,
                f"Alert created from detection '{raw_class}' ({confidence * 100:.1f}% confidence) -> priority={priority}.",
                ts,
            ),
        )

        recipients = _resolve_target_recipients(conn, priority=priority, patient=patient)
        pat_label = (
            f"{patient['patient_code']} (Bed {bed_number or 'Unassigned'})"
            if patient
            else "Unassigned ICU Stream"
        )
        title = f"{priority.upper()}: {CONDITION_LABELS.get(condition, condition)}"
        message = f"{pat_label} — detected '{raw_class}' at {confidence * 100:.1f}% confidence."

        for rec in recipients:
            nid = f"NTF-{uuid.uuid4().hex[:10].upper()}"
            conn.execute(
                """
                INSERT INTO notifications (
                    id, alert_id, recipient_user_id, recipient_role, priority,
                    title, message, is_read, is_acknowledged, delivery_channel, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 'in_app_ws', ?)
                """,
                (nid, alert_id, rec["id"], rec["role"], priority, title, message, ts),
            )
            recipient_ids.add(rec["id"])
            recipient_notifications.append(
                {
                    "id": nid,
                    "alert_id": alert_id,
                    "recipient_user_id": rec["id"],
                    "recipient_role": rec["role"],
                    "priority": priority,
                    "title": title,
                    "message": message,
                    "created_at": ts,
                    "evidence_url": evidence_url,
                    "condition": condition,
                    "patient_id": patient_id,
                    "bed_number": bed_number,
                }
            )

    alert_record = get_alert_detail(alert_id)
    if recipient_ids and alert_record:
        await ws_manager.send_to_users(
            recipient_ids,
            {
                "type": "new_alert",
                "alert": alert_record,
                "notifications": recipient_notifications,
            },
        )
    return alert_record


async def evaluate_predictions_for_alerts(
    *,
    analysis_record: Dict[str, Any],
    patient_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Inspects real YOLO26 predictions from an inference run:
    - Updates patient's latest real prediction condition if patient_id is provided.
    - Creates real alerts for qualifying conditions (partially_covered, displaced, removed, uncertain).
    """
    preds = analysis_record.get("predictions") or []
    evidence_url = analysis_record.get("annotated_url") or analysis_record.get("original_url")
    analysis_id = analysis_record.get("id")
    created_at = analysis_record.get("created_at") or now_iso()

    # Deduplicate by highest-confidence prediction per qualifying condition per analysis
    best_by_condition: Dict[str, Dict[str, Any]] = {}
    best_overall: Optional[tuple[str, float]] = None

    for pred in preds:
        raw_cls = str(pred.get("class") or "")
        cond = classify_mask_condition(raw_cls)
        conf = float(pred.get("confidence", 0.0))
        if cond:
            if best_overall is None or conf > best_overall[1]:
                best_overall = (cond, conf)
            if cond in CONDITION_TO_PRIORITY:
                prev = best_by_condition.get(cond)
                if prev is None or conf > float(prev.get("confidence", 0.0)):
                    best_by_condition[cond] = pred

    if patient_id and best_overall:
        update_patient_latest_inference(
            patient_id,
            analysis_id=analysis_id,
            condition=best_overall[0],
            analyzed_at=created_at,
        )

    created_alerts: List[Dict[str, Any]] = []
    for cond, pred in best_by_condition.items():
        alert = await create_alert_and_dispatch(
            analysis_id=analysis_id,
            patient_id=patient_id,
            condition=cond,
            raw_class=str(pred.get("class") or cond),
            confidence=float(pred.get("confidence", 0.0)),
            evidence_url=evidence_url,
        )
        if alert:
            created_alerts.append(alert)

    return created_alerts


def _serialize_alert_row(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


def list_alerts(
    *,
    user: Dict[str, Any],
    tab: Optional[str] = None,
    patient_id: Optional[str] = None,
    bed_number: Optional[str] = None,
    condition: Optional[str] = None,
    priority: Optional[str] = None,
    assigned_staff_id: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []

    # Role-based scoping
    if user["role"] == "caretaker":
        clauses.append("(a.assigned_caretaker_id = ? OR a.assigned_staff_id = ? OR a.priority IN ('medium', 'verification'))")
        params.extend([user["id"], user["id"]])

    if tab == "critical":
        clauses.append("a.priority = 'critical' AND a.status != 'resolved'")
    elif tab == "high":
        clauses.append("a.priority = 'high' AND a.status != 'resolved'")
    elif tab == "medium":
        clauses.append("a.priority IN ('medium', 'verification') AND a.status != 'resolved'")
    elif tab == "unacknowledged":
        clauses.append("a.acknowledged_at IS NULL AND a.status != 'resolved'")
    elif tab == "resolved":
        clauses.append("a.status = 'resolved'")

    if patient_id and patient_id != "all":
        clauses.append("a.patient_id = ?")
        params.append(patient_id)
    if bed_number:
        clauses.append("a.bed_number LIKE ?")
        params.append(f"%{bed_number.strip()}%")
    if condition and condition != "all":
        clauses.append("a.condition = ?")
        params.append(condition)
    if priority and priority != "all":
        clauses.append("a.priority = ?")
        params.append(priority)
    if assigned_staff_id and assigned_staff_id != "all":
        clauses.append(
            "(a.assigned_staff_id = ? OR a.assigned_doctor_id = ? OR a.assigned_nurse_id = ? OR a.assigned_caretaker_id = ?)"
        )
        params.extend([assigned_staff_id] * 4)
    if status and status != "all":
        clauses.append("a.status = ?")
        params.append(status)
    if date_from:
        clauses.append("a.created_at >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("a.created_at <= ?")
        params.append(date_to)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT a.*,
                   p.patient_code, p.display_name AS patient_name,
                   st.full_name AS assigned_staff_name,
                   doc.full_name AS assigned_doctor_name,
                   nur.full_name AS assigned_nurse_name,
                   care.full_name AS assigned_caretaker_name,
                   ack.full_name AS acknowledged_by_name,
                   res.full_name AS resolved_by_name
            FROM alerts a
            LEFT JOIN patients p ON p.id = a.patient_id
            LEFT JOIN users st ON st.id = a.assigned_staff_id
            LEFT JOIN users doc ON doc.id = a.assigned_doctor_id
            LEFT JOIN users nur ON nur.id = a.assigned_nurse_id
            LEFT JOIN users care ON care.id = a.assigned_caretaker_id
            LEFT JOIN users ack ON ack.id = a.acknowledged_by
            LEFT JOIN users res ON res.id = a.resolved_by
            {where_sql}
            ORDER BY a.created_at DESC
            LIMIT 200
            """,
            params,
        ).fetchall()
    return [_serialize_alert_row(r) for r in rows]


def get_alert_detail(alert_id: str) -> Optional[Dict[str, Any]]:
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT a.*,
                   p.patient_code, p.display_name AS patient_name,
                   st.full_name AS assigned_staff_name,
                   doc.full_name AS assigned_doctor_name,
                   nur.full_name AS assigned_nurse_name,
                   care.full_name AS assigned_caretaker_name,
                   ack.full_name AS acknowledged_by_name,
                   res.full_name AS resolved_by_name
            FROM alerts a
            LEFT JOIN patients p ON p.id = a.patient_id
            LEFT JOIN users st ON st.id = a.assigned_staff_id
            LEFT JOIN users doc ON doc.id = a.assigned_doctor_id
            LEFT JOIN users nur ON nur.id = a.assigned_nurse_id
            LEFT JOIN users care ON care.id = a.assigned_caretaker_id
            LEFT JOIN users ack ON ack.id = a.acknowledged_by
            LEFT JOIN users res ON res.id = a.resolved_by
            WHERE a.id = ?
            """,
            (alert_id,),
        ).fetchone()
        if not row:
            return None

        history = conn.execute(
            "SELECT * FROM alert_action_history WHERE alert_id = ? ORDER BY created_at ASC",
            (alert_id,),
        ).fetchall()
        notes = conn.execute(
            "SELECT * FROM staff_notes WHERE alert_id = ? ORDER BY created_at DESC",
            (alert_id,),
        ).fetchall()
        acks = conn.execute(
            "SELECT * FROM alert_acknowledgements WHERE alert_id = ? ORDER BY created_at DESC",
            (alert_id,),
        ).fetchall()

    data = _serialize_alert_row(row)
    data["action_history"] = [dict(h) for h in history]
    data["notes"] = [dict(n) for n in notes]
    data["acknowledgements"] = [dict(k) for k in acks]
    return data


async def acknowledge_alert(
    alert_id: str,
    *,
    user: Dict[str, Any],
    note: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if not existing:
            return None
        new_status = "acknowledged" if existing["status"] == "active" else existing["status"]
        conn.execute(
            """
            UPDATE alerts
            SET acknowledged_by = COALESCE(acknowledged_by, ?),
                acknowledged_at = COALESCE(acknowledged_at, ?),
                status = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (user["id"], ts, new_status, ts, alert_id),
        )
        conn.execute(
            """
            INSERT INTO alert_acknowledgements (alert_id, user_id, user_name, user_role, action, note, created_at)
            VALUES (?, ?, ?, ?, 'acknowledged', ?, ?)
            """,
            (alert_id, user["id"], user["full_name"], user["role"], note, ts),
        )
        conn.execute(
            """
            UPDATE notifications
            SET is_acknowledged = 1, acknowledged_at = COALESCE(acknowledged_at, ?),
                is_read = 1, read_at = COALESCE(read_at, ?)
            WHERE alert_id = ? AND recipient_user_id = ?
            """,
            (ts, ts, alert_id, user["id"]),
        )
        conn.execute(
            """
            INSERT INTO alert_action_history (alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at)
            VALUES (?, ?, ?, ?, 'acknowledged', ?, ?)
            """,
            (
                alert_id,
                user["id"],
                user["full_name"],
                user["role"],
                note or "Staff acknowledged alert.",
                ts,
            ),
        )

    detail = get_alert_detail(alert_id)
    if detail:
        await ws_manager.broadcast_all({"type": "alert_updated", "alert": detail})
    return detail


async def assign_alert_staff(
    alert_id: str,
    *,
    staff_user_id: str,
    actor: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        staff = conn.execute("SELECT * FROM users WHERE id = ?", (staff_user_id,)).fetchone()
        if not existing or not staff:
            return None

        col_map = {
            "doctor": "assigned_doctor_id",
            "nurse": "assigned_nurse_id",
            "caretaker": "assigned_caretaker_id",
        }
        extra_col = col_map.get(staff["role"])
        if extra_col:
            conn.execute(
                f"UPDATE alerts SET assigned_staff_id = ?, {extra_col} = ?, updated_at = ? WHERE id = ?",
                (staff_user_id, staff_user_id, ts, alert_id),
            )
        else:
            conn.execute(
                "UPDATE alerts SET assigned_staff_id = ?, updated_at = ? WHERE id = ?",
                (staff_user_id, ts, alert_id),
            )

        conn.execute(
            """
            INSERT INTO alert_action_history (alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at)
            VALUES (?, ?, ?, ?, 'assigned_staff', ?, ?)
            """,
            (
                alert_id,
                actor["id"],
                actor["full_name"],
                actor["role"],
                f"Assigned to {staff['full_name']} ({staff['role']}).",
                ts,
            ),
        )

        # Create direct notification for newly assigned staff member
        nid = f"NTF-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO notifications (
                id, alert_id, recipient_user_id, recipient_role, priority,
                title, message, is_read, is_acknowledged, delivery_channel, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 'in_app_ws', ?)
            """,
            (
                nid,
                alert_id,
                staff["id"],
                staff["role"],
                existing["priority"],
                f"Assigned Alert ({existing['priority'].upper()})",
                f"You were assigned to {alert_id} ({existing['condition']}).",
                ts,
            ),
        )

    detail = get_alert_detail(alert_id)
    if detail:
        await ws_manager.send_to_users(
            {staff_user_id},
            {"type": "alert_assigned", "alert": detail},
        )
        await ws_manager.broadcast_all({"type": "alert_updated", "alert": detail})
    return detail


async def add_alert_note(
    alert_id: str,
    *,
    user: Dict[str, Any],
    note_type: str,
    content: str,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT id FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if not existing:
            return None
        conn.execute(
            """
            INSERT INTO staff_notes (alert_id, author_user_id, author_name, author_role, note_type, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (alert_id, user["id"], user["full_name"], user["role"], note_type, content.strip(), ts),
        )
        conn.execute(
            """
            INSERT INTO alert_action_history (alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (alert_id, user["id"], user["full_name"], user["role"], f"note:{note_type}", content.strip(), ts),
        )
        conn.execute("UPDATE alerts SET updated_at = ? WHERE id = ?", (ts, alert_id))
    detail = get_alert_detail(alert_id)
    if detail:
        await ws_manager.broadcast_all({"type": "alert_updated", "alert": detail})
    return detail


async def update_alert_workflow_status(
    alert_id: str,
    *,
    user: Dict[str, Any],
    new_status: str,
    note: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if not existing:
            return None
        conn.execute(
            """
            UPDATE alerts
            SET status = ?,
                acknowledged_by = COALESCE(acknowledged_by, ?),
                acknowledged_at = COALESCE(acknowledged_at, ?),
                updated_at = ?
            WHERE id = ?
            """,
            (new_status, user["id"], ts, ts, alert_id),
        )
        conn.execute(
            """
            INSERT INTO alert_action_history (alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert_id,
                user["id"],
                user["full_name"],
                user["role"],
                f"status:{new_status}",
                note or f"Status updated to {new_status}.",
                ts,
            ),
        )
    detail = get_alert_detail(alert_id)
    if detail:
        await ws_manager.broadcast_all({"type": "alert_updated", "alert": detail})
    return detail


async def resolve_alert(
    alert_id: str,
    *,
    user: Dict[str, Any],
    resolution_note: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    ts = now_iso()
    with db_session() as conn:
        existing = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if not existing:
            return None
        if not existing["acknowledged_at"]:
            # Enforce explicit acknowledgement before/with resolution
            conn.execute(
                """
                INSERT INTO alert_acknowledgements (alert_id, user_id, user_name, user_role, action, note, created_at)
                VALUES (?, ?, ?, ?, 'acknowledged_on_resolve', ?, ?)
                """,
                (alert_id, user["id"], user["full_name"], user["role"], resolution_note, ts),
            )
        conn.execute(
            """
            UPDATE alerts
            SET status = 'resolved',
                acknowledged_by = COALESCE(acknowledged_by, ?),
                acknowledged_at = COALESCE(acknowledged_at, ?),
                resolved_by = ?,
                resolved_at = ?,
                resolution_note = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                user["id"],
                ts,
                user["id"],
                ts,
                (resolution_note or "Resolved by clinical staff.").strip(),
                ts,
                alert_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO alert_action_history (alert_id, actor_user_id, actor_name, actor_role, action_type, details, created_at)
            VALUES (?, ?, ?, ?, 'resolved', ?, ?)
            """,
            (
                alert_id,
                user["id"],
                user["full_name"],
                user["role"],
                (resolution_note or "Alert explicitly resolved by clinical staff.").strip(),
                ts,
            ),
        )
    detail = get_alert_detail(alert_id)
    if detail:
        await ws_manager.broadcast_all({"type": "alert_resolved", "alert": detail})
    return detail


def list_user_notifications(user_id: str, limit: int = 50) -> Dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT n.*, a.condition, a.status AS alert_status, a.patient_id, a.bed_number, a.evidence_url
            FROM notifications n
            JOIN alerts a ON a.id = n.alert_id
            WHERE n.recipient_user_id = ?
            ORDER BY n.created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
        unread = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notifications WHERE recipient_user_id = ? AND is_read = 0",
            (user_id,),
        ).fetchone()
    return {
        "unread_count": int(unread["cnt"] or 0) if unread else 0,
        "items": [dict(r) for r in rows],
    }


def mark_notification_read(notification_id: str, user_id: str) -> bool:
    ts = now_iso()
    with db_session() as conn:
        cur = conn.execute(
            """
            UPDATE notifications
            SET is_read = 1, read_at = COALESCE(read_at, ?)
            WHERE id = ? AND recipient_user_id = ?
            """,
            (ts, notification_id, user_id),
        )
        return cur.rowcount > 0


def mark_all_notifications_read(user_id: str) -> int:
    ts = now_iso()
    with db_session() as conn:
        cur = conn.execute(
            """
            UPDATE notifications
            SET is_read = 1, read_at = COALESCE(read_at, ?)
            WHERE recipient_user_id = ? AND is_read = 0
            """,
            (ts, user_id),
        )
        return cur.rowcount


async def check_and_run_escalations() -> List[Dict[str, Any]]:
    """
    Escalates critical alerts that remain unacknowledged beyond the configured escalation_minutes.
    """
    now = datetime.now(timezone.utc)
    escalated_alerts: List[Dict[str, Any]] = []

    with db_session() as conn:
        rule = conn.execute(
            "SELECT escalation_minutes FROM alert_routing_rules WHERE priority = 'critical'"
        ).fetchone()
        esc_minutes = int(rule["escalation_minutes"]) if rule else 5
        cutoff_iso = (now - timedelta(minutes=esc_minutes)).isoformat()

        overdue = conn.execute(
            """
            SELECT * FROM alerts
            WHERE priority = 'critical'
              AND acknowledged_at IS NULL
              AND status != 'resolved'
              AND escalated = 0
              AND created_at <= ?
            """,
            (cutoff_iso,),
        ).fetchall()

        if not overdue:
            return []

        senior_staff = conn.execute(
            "SELECT id, role FROM users WHERE is_active = 1 AND role IN ('doctor', 'admin')"
        ).fetchall()
        ts = now_iso()

        for alert in overdue:
            conn.execute(
                "UPDATE alerts SET escalated = 1, escalated_at = ?, updated_at = ? WHERE id = ?",
                (ts, ts, alert["id"]),
            )
            conn.execute(
                """
                INSERT INTO alert_action_history (alert_id, actor_name, actor_role, action_type, details, created_at)
                VALUES (?, 'Escalation Monitor', 'system', 'escalated', ?, ?)
                """,
                (
                    alert["id"],
                    f"Critical alert unacknowledged after {esc_minutes} minute(s); escalated to attending physicians & command admin.",
                    ts,
                ),
            )
            for staff in senior_staff:
                nid = f"NTF-{uuid.uuid4().hex[:10].upper()}"
                conn.execute(
                    """
                    INSERT INTO notifications (
                        id, alert_id, recipient_user_id, recipient_role, priority,
                        title, message, is_read, is_acknowledged, delivery_channel, created_at
                    ) VALUES (?, ?, ?, ?, 'critical', ?, ?, 0, 0, 'in_app_ws', ?)
                    """,
                    (
                        nid,
                        alert["id"],
                        staff["id"],
                        staff["role"],
                        f"ESCALATED CRITICAL ALERT: {alert['id']}",
                        f"Unacknowledged > {esc_minutes}m ({alert['condition']} · Bed {alert['bed_number'] or 'Unassigned'}).",
                        ts,
                    ),
                )
            escalated_alerts.append(dict(alert))

    for item in escalated_alerts:
        detail = get_alert_detail(item["id"])
        if detail:
            await ws_manager.broadcast_roles(
                {"doctor", "admin"},
                {"type": "alert_escalated", "alert": detail},
            )
    return escalated_alerts
