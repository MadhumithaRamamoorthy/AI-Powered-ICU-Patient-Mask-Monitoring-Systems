import json
from typing import Any, Dict, List, Set

from fastapi import WebSocket


class NotificationWSManager:
    """Manages active WebSocket connections keyed by authenticated user ID and role."""

    def __init__(self) -> None:
        self._connections: Dict[str, List[Dict[str, Any]]] = {}

    async def connect(self, websocket: WebSocket, user_id: str, role: str) -> None:
        await websocket.accept()
        self._connections.setdefault(user_id, []).append(
            {"ws": websocket, "role": role}
        )

    def disconnect(self, websocket: WebSocket, user_id: str) -> None:
        conns = self._connections.get(user_id, [])
        self._connections[user_id] = [c for c in conns if c["ws"] is not websocket]
        if not self._connections[user_id]:
            self._connections.pop(user_id, None)

    async def send_to_users(self, user_ids: Set[str], payload: Dict[str, Any]) -> None:
        message = json.dumps(payload)
        dead: List[tuple[str, WebSocket]] = []
        for uid in list(user_ids):
            for entry in list(self._connections.get(uid, [])):
                try:
                    await entry["ws"].send_text(message)
                except Exception:
                    dead.append((uid, entry["ws"]))
        for uid, ws in dead:
            self.disconnect(ws, uid)

    async def broadcast_roles(self, roles: Set[str], payload: Dict[str, Any]) -> None:
        message = json.dumps(payload)
        dead: List[tuple[str, WebSocket]] = []
        for uid, entries in list(self._connections.items()):
            for entry in list(entries):
                if entry["role"] in roles:
                    try:
                        await entry["ws"].send_text(message)
                    except Exception:
                        dead.append((uid, entry["ws"]))
        for uid, ws in dead:
            self.disconnect(ws, uid)

    async def broadcast_all(self, payload: Dict[str, Any]) -> None:
        message = json.dumps(payload)
        dead: List[tuple[str, WebSocket]] = []
        for uid, entries in list(self._connections.items()):
            for entry in list(entries):
                try:
                    await entry["ws"].send_text(message)
                except Exception:
                    dead.append((uid, entry["ws"]))
        for uid, ws in dead:
            self.disconnect(ws, uid)


ws_manager = NotificationWSManager()
