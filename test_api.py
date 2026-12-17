"""
Comprehensive verification tests for ICU GUARD AI Command Center (v2.0).
Uses an isolated temporary SQLite database so production icu_guard.db stays clean.
"""
import asyncio
import io
import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import database.db as db_mod  # noqa: E402
from main import app  # noqa: E402
from services.alert_service import (  # noqa: E402
    check_and_run_escalations,
    evaluate_predictions_for_alerts,
)
from services.roboflow_service import (  # noqa: E402
    _STATE,
    _is_credit_error,
    get_config,
    parse_workflow_response,
    reset_api_state,
)

SAMPLE_ROBOFLOW_RESPONSE = [
    {
        "predictions": {
            "image": {"width": 1280, "height": 720},
            "predictions": [
                {
                    "width": 133,
                    "height": 86,
                    "x": 612.5,
                    "y": 451,
                    "confidence": 0.9521484375,
                    "class_id": 12,
                    "class": "patient_face",
                    "detection_id": "62b4cba6-5a49-4f7d-bd70-736cbabb72d1",
                    "parent_id": "image.[0]",
                }
            ],
        },
        "detection_count": 1,
        "class_counts": {"patient_face": 1},
        "event_id": "",
        "event_error": False,
    }
]


def _login(client: TestClient, username: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def run_tests() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_mod.DB_PATH = Path(tmpdir) / "test_icu_guard.db"
        db_mod.init_db()
        reset_api_state()
        client = TestClient(app)

        # 1. Config & preserved Roboflow response parsing
        cfg = get_config()
        assert cfg["workflow_id"] == "icu-guard-ai-mask-position-review-1797328748098"
        assert cfg["endpoint"] == (
            "https://serverless.roboflow.com/madhutaes-workspace/workflows/"
            "icu-guard-ai-mask-position-review-1797328748098"
        )
        preds, counts, w, h, _ = parse_workflow_response(SAMPLE_ROBOFLOW_RESPONSE, 640, 480)
        assert w == 1280 and h == 720 and counts == {"patient_face": 1} and len(preds) == 1

        # 2. Credit-exhausted gating & validation
        assert _is_credit_error(402, "Insufficient credits") is True
        r_bad = client.post(
            "/api/analyze/image",
            files={"file": ("bad.txt", b"invalid", "text/plain")},
        )
        assert r_bad.status_code == 400
        _STATE.credits_exhausted = True
        _STATE.last_error = "Simulated insufficient credits"
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="JPEG")
        r_paused = client.post(
            "/api/analyze/image",
            files={"file": ("test.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert r_paused.status_code == 402
        assert r_paused.json()["credits_exhausted"] is True
        reset_api_state()

        # 3. Authentication & RBAC
        assert client.get("/api/alerts").status_code == 401
        admin_tok = _login(client, "admin", "Admin@123")
        doc_tok = _login(client, "dr.sharma", "Doctor@123")
        nurse_tok = _login(client, "nurse.priya", "Nurse@123")
        care_tok = _login(client, "care.ravi", "Care@123")

        # Doctor cannot access admin staff creation or routing edits
        assert (
            client.post(
                "/api/staff",
                headers={"Authorization": f"Bearer {doc_tok}"},
                json={
                    "username": "x",
                    "full_name": "X",
                    "role": "nurse",
                    "password": "Password1",
                },
            ).status_code
            == 403
        )
        assert (
            client.put(
                "/api/alerts/routing/critical",
                headers={"Authorization": f"Bearer {nurse_tok}"},
                json={
                    "notify_doctor": True,
                    "notify_nurse": True,
                    "notify_caretaker": False,
                    "escalation_minutes": 5,
                },
            ).status_code
            == 403
        )

        # 4. Admin creates ICU bed & patient assigned to Doctor + Nurse + Caretaker
        bed_res = client.post(
            "/api/beds",
            headers={"Authorization": f"Bearer {admin_tok}"},
            json={"room_number": "ICU-204", "bed_number": "BED-04", "ward": "ICU-A"},
        )
        assert bed_res.status_code == 200, bed_res.text
        bed_id = bed_res.json()["id"]

        pat_res = client.post(
            "/api/patients",
            headers={"Authorization": f"Bearer {admin_tok}"},
            json={
                "patient_code": "PAT-901",
                "display_name": "ICU Patient 901",
                "bed_id": bed_id,
                "assigned_doctor_id": "user_doctor",
                "assigned_nurse_id": "user_nurse",
                "assigned_caretaker_id": "user_caretaker",
                "monitoring_status": "active",
                "configured_mask_type": "Non-Rebreather Mask",
            },
        )
        assert pat_res.status_code == 200, pat_res.text
        patient_id = pat_res.json()["id"]

        # 5. Save an analysis & trigger real alert pipeline for displaced & removed mask
        saved_analysis = db_mod.save_analysis(
            analysis_id="test_analysis_001",
            input_type="image",
            source_filename="bed04.jpg",
            original_file=None,
            annotated_file=None,
            image_width=1280,
            image_height=720,
            detection_count=2,
            class_counts={"displaced": 1, "removed": 1},
            predictions=[
                {
                    "class": "displaced",
                    "confidence": 0.91,
                    "x": 500,
                    "y": 300,
                    "width": 100,
                    "height": 80,
                    "x1": 450,
                    "y1": 260,
                    "x2": 550,
                    "y2": 340,
                },
                {
                    "class": "removed",
                    "confidence": 0.96,
                    "x": 510,
                    "y": 310,
                    "width": 90,
                    "height": 70,
                    "x1": 465,
                    "y1": 275,
                    "x2": 555,
                    "y2": 345,
                },
            ],
            frame_summaries=[],
            raw_response={},
            duration_ms=120,
            status="success",
            patient_id=patient_id,
            bed_id=bed_id,
        )
        alerts = asyncio.run(
            evaluate_predictions_for_alerts(
                analysis_record=saved_analysis,
                patient_id=patient_id,
            )
        )
        assert len(alerts) == 2
        crit_alert = next(a for a in alerts if a["priority"] == "critical")
        assert crit_alert["status"] == "active"

        # 6. Verify Doctor and Nurse both received notifications, Caretaker did not receive critical alert
        doc_notifs = client.get(
            "/api/notifications",
            headers={"Authorization": f"Bearer {doc_tok}"},
        ).json()
        nurse_notifs = client.get(
            "/api/notifications",
            headers={"Authorization": f"Bearer {nurse_tok}"},
        ).json()
        care_notifs = client.get(
            "/api/notifications",
            headers={"Authorization": f"Bearer {care_tok}"},
        ).json()
        assert doc_notifs["unread_count"] == 2
        assert nurse_notifs["unread_count"] == 2
        assert care_notifs["unread_count"] == 0

        # 7. Caretaker cannot resolve clinical alerts; Doctor/Nurse can acknowledge, note, and resolve
        assert (
            client.post(
                f"/api/alerts/{crit_alert['id']}/resolve",
                headers={"Authorization": f"Bearer {care_tok}"},
                json={"resolution_note": "Attempt"},
            ).status_code
            == 403
        )
        ack_res = client.post(
            f"/api/alerts/{crit_alert['id']}/acknowledge",
            headers={"Authorization": f"Bearer {nurse_tok}"},
            json={"note": "Responding at Bed 04"},
        )
        assert ack_res.status_code == 200
        assert ack_res.json()["status"] == "acknowledged"

        note_res = client.post(
            f"/api/alerts/{crit_alert['id']}/notes",
            headers={"Authorization": f"Bearer {doc_tok}"},
            json={"note_type": "clinical_review", "content": "SpO2 stable at 97%; mask re-secured."},
        )
        assert note_res.status_code == 200

        res_res = client.post(
            f"/api/alerts/{crit_alert['id']}/resolve",
            headers={"Authorization": f"Bearer {doc_tok}"},
            json={"resolution_note": "Mask repositioned and verified."},
        )
        assert res_res.status_code == 200
        resolved_data = res_res.json()
        assert resolved_data["status"] == "resolved"
        action_types = [h["action_type"] for h in resolved_data["action_history"]]
        assert "created" in action_types
        assert "acknowledged" in action_types
        assert "note:clinical_review" in action_types
        assert "resolved" in action_types

        # 8. Test WebSocket authentication & ping/pong
        with client.websocket_connect(f"/api/ws/notifications?token={doc_tok}") as ws:
            hello = json.loads(ws.receive_text())
            assert hello["type"] == "connected"
            assert hello["role"] == "doctor"
            ws.send_text("ping")
            pong = json.loads(ws.receive_text())
            assert pong["type"] == "pong"

        # 9. Test critical alert escalation check on an overdue unacknowledged critical alert
        with db_mod.db_session() as conn:
            conn.execute(
                """
                INSERT INTO alerts (
                    id, analysis_id, patient_id, bed_number, room_number,
                    condition, raw_class, confidence, priority, status,
                    created_at, updated_at
                ) VALUES (
                    'ALT-OVERDUE1', 'test_analysis_001', ?, 'BED-04', 'ICU-204',
                    'removed', 'removed', 0.94, 'critical', 'active',
                    '2020-01-01T00:00:00+00:00', '2020-01-01T00:00:00+00:00'
                )
                """,
                (patient_id,),
            )
        esc = asyncio.run(check_and_run_escalations())
        assert len(esc) == 1 and esc[0]["id"] == "ALT-OVERDUE1"

        # 10. Dashboard stats match real saved records
        stats = client.get("/api/dashboard/stats").json()
        assert stats["total_monitored_patients"] == 1
        assert stats["mask_status_counts"]["displaced"] == 1
        assert stats["mask_status_counts"]["removed"] == 1
        assert len(stats["patient_monitoring_rows"]) == 1

        print("ALL_COMMAND_CENTER_TESTS_PASSED")


if __name__ == "__main__":
    run_tests()
