#!/usr/bin/env python3
"""
Local HTTP Server for 《年终述职》 (Year-End Review Card Game).

All communication with the referee goes through the in-memory GameSession:
- GET /api/state returns the latest published human view (never leaks hidden CPU hands).
- POST /api/move validates synchronously under the session lock and returns 400 on rejection.
- POST /api/new-game, /api/next-round, /api/lobby submit events to the referee's asyncio.Queue.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from game_session import GameSession

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"


class GameHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], session: GameSession) -> None:
        self.session = session
        super().__init__(server_address, GameHTTPHandler)


class GameHTTPHandler(SimpleHTTPRequestHandler):
    server: GameHTTPServer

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
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def do_GET(self) -> None:
        route = self.path.split("?")[0]
        if route == "/api/state":
            self._send_json(self.server.session.get_view())
            return
        if route == "/api/config":
            self._send_json(self.server.session.get_config())
            return
        super().do_GET()

    def do_POST(self) -> None:
        route = self.path.split("?")[0]
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        session = self.server.session
        try:
            if route == "/api/move":
                ok, err = session.validate_human_move(body)
                if not ok:
                    self._send_json({"ok": False, "error": err}, HTTPStatus.BAD_REQUEST)
                    return
                session.submit({"type": "human_move", "payload": body})
                self._send_json({"ok": True})
            elif route == "/api/new-game":
                session.submit({"type": "new_game", "payload": body})
                self._send_json({"ok": True})
            elif route == "/api/next-round":
                session.submit({"type": "next_round", "payload": body})
                self._send_json({"ok": True})
            elif route == "/api/lobby":
                session.submit({"type": "return_lobby", "payload": body})
                self._send_json({"ok": True})
            else:
                self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str, port: int, session: GameSession) -> GameHTTPServer:
    return GameHTTPServer((host, port), session)
