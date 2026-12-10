#!/usr/bin/env python3
"""
Local Web Server for 《年终述职》 (Year-End Review Card Game).

Security / Privacy guarantee:
- Reads ONLY state/human_view.json (NEVER state/game_state.json).
- Writes human actions atomically to state/event_inbox.json for the Python referee loop.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from engine import HUMAN_VIEW_PATH, STATE_DIR, init_lobby_view, write_json_atomic

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
EVENT_INBOX_PATH = STATE_DIR / "event_inbox.json"

_event_lock = threading.Lock()


class GameHTTPHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep server stdout clean
        pass

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 65536:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/api/state":
            if not HUMAN_VIEW_PATH.exists():
                view = init_lobby_view()
            else:
                view = None
                for _ in range(8):
                    try:
                        view = json.loads(HUMAN_VIEW_PATH.read_text(encoding="utf-8"))
                        break
                    except (json.JSONDecodeError, OSError):
                        time.sleep(0.015)
                if view is None:
                    view = {"phase": "loading", "status_banner": "Syncing table state..."}
            self._send_json(view)
            return
        super().do_GET()

    def do_POST(self) -> None:
        route = self.path.split("?")[0]
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if route == "/api/new-game":
            event = self._enqueue_event("new_game", body)
            self._send_json({"ok": True, "event_id": event["event_id"]})
        elif route == "/api/move":
            event = self._enqueue_event("human_move", body)
            self._send_json({"ok": True, "event_id": event["event_id"]})
        elif route == "/api/next-round":
            event = self._enqueue_event("next_round", body)
            self._send_json({"ok": True, "event_id": event["event_id"]})
        elif route == "/api/lobby":
            event = self._enqueue_event("return_lobby", body)
            self._send_json({"ok": True, "event_id": event["event_id"]})
        else:
            self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)

    def _enqueue_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        with _event_lock:
            event = {
                "event_id": f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}",
                "type": event_type,
                "payload": payload,
                "created_at": time.time(),
            }
            write_json_atomic(EVENT_INBOX_PATH, event)
            return event


def main() -> None:
    parser = argparse.ArgumentParser(description="《年终述职》 Web UI Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    if not HUMAN_VIEW_PATH.exists():
        init_lobby_view()

    httpd = ThreadingHTTPServer((args.host, args.port), GameHTTPHandler)
    print(f"Year-End Review (《年终述职》) UI running at http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
