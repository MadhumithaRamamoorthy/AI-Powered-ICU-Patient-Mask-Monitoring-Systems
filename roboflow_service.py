import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)


class RoboflowAPIError(Exception):
    """Raised when a Roboflow Serverless Workflow call fails or credits are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "ROBOFLOW_ERROR",
        credits_exhausted: bool = False,
        raw_body: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.credits_exhausted = credits_exhausted
        self.raw_body = raw_body


@dataclass
class RoboflowState:
    credits_exhausted: bool = False
    last_error: Optional[str] = None
    last_checked_at: Optional[str] = None


_STATE = RoboflowState()


def get_config() -> Dict[str, Any]:
    api_url = (os.getenv("ROBOFLOW_API_URL") or "https://serverless.roboflow.com").strip().rstrip("/")
    api_key = (os.getenv("ROBOFLOW_API_KEY") or "").strip().strip('"').strip("'")
    workflow_id = (os.getenv("ROBOFLOW_WORKFLOW_ID") or "").strip().strip('"').strip("'")
    workspace = (os.getenv("ROBOFLOW_WORKSPACE_NAME") or "").strip().strip('"').strip("'")
    explicit_endpoint = (os.getenv("ROBOFLOW_WORKFLOW_ENDPOINT") or "").strip().strip('"').strip("'")
    input_field = (os.getenv("ROBOFLOW_INPUT_FIELD") or "image").strip()
    timeout_sec = float(os.getenv("REQUEST_TIMEOUT_SECONDS") or "30")

    endpoint = explicit_endpoint
    if not endpoint and workspace and workflow_id:
        endpoint = f"{api_url}/{workspace}/workflows/{workflow_id}"

    return {
        "api_url": api_url,
        "api_key": api_key,
        "workflow_id": workflow_id,
        "workspace": workspace,
        "endpoint": endpoint,
        "input_field": input_field,
        "timeout_sec": timeout_sec,
    }


def get_masked_endpoint() -> str:
    cfg = get_config()
    if cfg["endpoint"]:
        return cfg["endpoint"]
    if cfg["workflow_id"]:
        return f"{cfg['api_url']}/<workspace-required>/workflows/{cfg['workflow_id']}"
    return cfg["api_url"]


def get_health_snapshot() -> Dict[str, Any]:
    cfg = get_config()
    endpoint_configured = bool(cfg["endpoint"])
    workflow_configured = bool(cfg["api_key"] and cfg["workflow_id"] and endpoint_configured)
    api_available = workflow_configured and not _STATE.credits_exhausted
    return {
        "mode": "live" if api_available else "demo_preview",
        "api_available": api_available,
        "credits_exhausted": _STATE.credits_exhausted,
        "workflow_configured": workflow_configured,
        "workflow_id": cfg["workflow_id"],
        "endpoint_configured": endpoint_configured,
        "last_error": _STATE.last_error
        or (
            None
            if endpoint_configured
            else "Roboflow workflow endpoint requires ROBOFLOW_WORKSPACE_NAME (or full cURL endpoint URL) from your Roboflow Integrate Workflow screen."
        ),
        "last_checked_at": _STATE.last_checked_at,
    }


def reset_api_state() -> Dict[str, Any]:
    _STATE.credits_exhausted = False
    _STATE.last_error = None
    _STATE.last_checked_at = datetime.now(timezone.utc).isoformat()
    return get_health_snapshot()


def _is_credit_error(status_code: int, body_text: str) -> bool:
    if status_code in (402, 429):
        return True
    lower = (body_text or "").lower()
    credit_keywords = (
        "credit",
        "quota",
        "insufficient",
        "billing",
        "payment required",
        "plan limit",
        "usage limit",
        "exceeded",
    )
    if status_code == 403 and any(kw in lower for kw in credit_keywords):
        return True
    return any(kw in lower for kw in ("insufficient credit", "out of credit", "credits exhausted", "quota exceeded"))


def parse_workflow_response(
    raw_json: Any,
    fallback_width: int,
    fallback_height: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int, int, Optional[str]]:
    """
    Parses the actual Roboflow Workflow JSON response structure:
    [
      {
        "predictions": {
          "image": {"width": 1280, "height": 720},
          "predictions": [
            {
              "width": 133, "height": 86, "x": 612.5, "y": 451,
              "confidence": 0.9521484375, "class_id": 12,
              "class": "patient_face", "detection_id": "...", "parent_id": "image.[0]"
            }
          ]
        },
        "detection_count": 1,
        "class_counts": {"patient_face": 1},
        "event_id": "",
        "event_error": false
      }
    ]
    Also handles {"outputs": [ ... ]} if the Serverless HTTP wrapper wraps the list.
    """
    payload_item: Dict[str, Any] = {}
    if isinstance(raw_json, list) and len(raw_json) > 0 and isinstance(raw_json[0], dict):
        payload_item = raw_json[0]
    elif isinstance(raw_json, dict):
        outputs = raw_json.get("outputs")
        if isinstance(outputs, list) and len(outputs) > 0 and isinstance(outputs[0], dict):
            payload_item = outputs[0]
        else:
            payload_item = raw_json

    pred_block = payload_item.get("predictions")
    raw_preds: List[Dict[str, Any]] = []
    img_w = fallback_width
    img_h = fallback_height

    if isinstance(pred_block, dict):
        img_meta = pred_block.get("image") or {}
        img_w = int(img_meta.get("width") or fallback_width)
        img_h = int(img_meta.get("height") or fallback_height)
        if isinstance(pred_block.get("predictions"), list):
            raw_preds = pred_block["predictions"]
    elif isinstance(pred_block, list):
        raw_preds = pred_block

    parsed_predictions: List[Dict[str, Any]] = []
    computed_counts: Dict[str, int] = {}

    for item in raw_preds:
        if not isinstance(item, dict):
            continue
        cx = float(item.get("x", 0.0))
        cy = float(item.get("y", 0.0))
        bw = float(item.get("width", 0.0))
        bh = float(item.get("height", 0.0))
        x1 = max(0.0, cx - bw / 2.0)
        y1 = max(0.0, cy - bh / 2.0)
        x2 = min(float(img_w), cx + bw / 2.0) if img_w > 0 else cx + bw / 2.0
        y2 = min(float(img_h), cy + bh / 2.0) if img_h > 0 else cy + bh / 2.0
        cls_name = str(item.get("class") or "unknown")
        computed_counts[cls_name] = computed_counts.get(cls_name, 0) + 1

        parsed_predictions.append(
            {
                "class": cls_name,
                "class_id": item.get("class_id"),
                "confidence": float(item.get("confidence", 0.0)),
                "x": cx,
                "y": cy,
                "width": bw,
                "height": bh,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "detection_id": item.get("detection_id"),
                "parent_id": item.get("parent_id"),
            }
        )

    api_class_counts = payload_item.get("class_counts")
    if isinstance(api_class_counts, dict) and api_class_counts:
        class_counts = {str(k): int(v) for k, v in api_class_counts.items()}
    else:
        class_counts = computed_counts

    # Optional visualization image if workflow includes a visualization block
    annotated_b64: Optional[str] = None
    for key in ("output_image", "visualization", "annotated_image", "image"):
        val = payload_item.get(key)
        if isinstance(val, dict) and isinstance(val.get("value"), str):
            annotated_b64 = val["value"]
            break
        if isinstance(val, str) and len(val) > 100:
            annotated_b64 = val
            break

    return parsed_predictions, class_counts, img_w, img_h, annotated_b64


async def run_workflow_inference(
    image_b64: str,
    image_width: int,
    image_height: int,
) -> Dict[str, Any]:
    """
    Executes a single non-retried request against the configured Roboflow Workflow endpoint.
    Never retries failed paid inference requests automatically.
    """
    if _STATE.credits_exhausted:
        raise RoboflowAPIError(
            _STATE.last_error
            or "Roboflow API credits are exhausted. Live requests are paused until reset.",
            status_code=402,
            code="CREDITS_EXHAUSTED",
            credits_exhausted=True,
        )

    cfg = get_config()
    if not cfg["api_key"] or not cfg["workflow_id"]:
        raise RoboflowAPIError(
            "ROBOFLOW_API_KEY or ROBOFLOW_WORKFLOW_ID is missing in backend/.env.",
            status_code=503,
            code="API_NOT_CONFIGURED",
        )

    if not cfg["endpoint"]:
        raise RoboflowAPIError(
            "Roboflow Workflow endpoint is incomplete: please provide the Integrate Workflow cURL snippet (containing your workspace slug / exact endpoint URL) and set ROBOFLOW_WORKSPACE_NAME in backend/.env.",
            status_code=503,
            code="ENDPOINT_INCOMPLETE",
        )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg['api_key']}",
    }
    body = {
        "inputs": {
            cfg["input_field"]: {
                "type": "base64",
                "value": image_b64,
            },
            "disable_event_logging": True,
            "input_type": "frame",
        }
    }

    t0 = time.perf_counter()
    _STATE.last_checked_at = datetime.now(timezone.utc).isoformat()

    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_sec"]) as client:
            resp = await client.post(cfg["endpoint"], headers=headers, json=body)
    except httpx.TimeoutException as exc:
        _STATE.last_error = f"Roboflow API request timed out after {cfg['timeout_sec']}s."
        raise RoboflowAPIError(
            _STATE.last_error,
            status_code=504,
            code="ROBOFLOW_TIMEOUT",
        ) from exc
    except httpx.RequestError as exc:
        _STATE.last_error = f"Unable to reach Roboflow API: {exc}"
        raise RoboflowAPIError(
            _STATE.last_error,
            status_code=503,
            code="ROBOFLOW_UNREACHABLE",
        ) from exc

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    if resp.status_code >= 400:
        body_text = resp.text[:1000]
        credits_out = _is_credit_error(resp.status_code, body_text)
        if credits_out:
            _STATE.credits_exhausted = True
            _STATE.last_error = (
                f"Roboflow API insufficient credits / quota exceeded (HTTP {resp.status_code}). "
                "Automatic inference requests paused."
            )
            raise RoboflowAPIError(
                _STATE.last_error,
                status_code=402,
                code="CREDITS_EXHAUSTED",
                credits_exhausted=True,
                raw_body=body_text,
            )

        _STATE.last_error = f"Roboflow API returned HTTP {resp.status_code}: {body_text}"
        raise RoboflowAPIError(
            _STATE.last_error,
            status_code=resp.status_code if resp.status_code in (400, 401, 403, 404) else 502,
            code="ROBOFLOW_HTTP_ERROR",
            raw_body=body_text,
        )

    try:
        raw_json = resp.json()
    except Exception as exc:
        raise RoboflowAPIError(
            "Roboflow API returned non-JSON response.",
            status_code=502,
            code="INVALID_RESPONSE",
            raw_body=resp.text[:500],
        ) from exc

    predictions, class_counts, img_w, img_h, annotated_b64 = parse_workflow_response(
        raw_json, image_width, image_height
    )
    _STATE.last_error = None

    return {
        "predictions": predictions,
        "class_counts": class_counts,
        "detection_count": len(predictions),
        "image_width": img_w,
        "image_height": img_h,
        "annotated_b64": annotated_b64,
        "raw_response": raw_json,
        "duration_ms": elapsed_ms,
        "workflow_id": cfg["workflow_id"],
    }
