#!/usr/bin/env python3
"""
Local HTTP Server for 《年终述职》 (Year-End Review Card Game).

Games live in a GameRegistry; every per-game route is scoped by game id:
- GET  /api/config                       static themes + card catalog (shared by all games)
- POST /api/games                        create a game (optional body: {"theme": ...}) -> {"game_id": ...}
- GET  /api/games/<id>/state             latest published human view (never leaks hidden CPU hands)
- POST /api/games/<id>/move              validated synchronously under the session lock; 400 on rejection
- POST /api/games/<id>/new-game|next-round|lobby
                                         submitted to that game's referee asyncio.Queue
Unknown game ids return 404 with {"code": "game_not_found"}.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import themes
from game_registry import GAME_ID_RE, GameRegistry, RegistryFullError

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"

# Every request currently acts as the single local human seat. Step 2 of online play replaces this with
# the player id bound to the caller's seat token; nothing else should assume a player id.
LOCAL_PLAYER_ID = "human"

_EVENT_ROUTES = {
    "new-game": "new_game",
    "next-round": "next_round",
    "lobby": "return_lobby",
}


def get_config() -> dict[str, Any]:
    return {
        "default_theme": themes.DEFAULT_THEME,
        "themes": themes.get_all_themes_payload(),
    }


class GameHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], registry: GameRegistry) -> None:
        self.registry = registry
        super().__init__(server_address, GameHTTPHandler)


def _split_game_route(route: str) -> tuple[str, str] | None:
    """'/api/games/<id>/<action>' -> (id, action); None if the route is not game-scoped."""
    parts = route.split("/")
    if len(parts) == 5 and parts[:3] == ["", "api", "games"] and GAME_ID_RE.match(parts[3]):
        return parts[3], parts[4]
    return None


class GameHTTPHandler(SimpleHTTPRequestHandler):
    server: GameHTTPServer

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep server stdout clean
        pass

    def end_headers(self) -> None:
        # Static files: always revalidate (cheap 304 when unchanged) so a browser never pairs a cached
        # index.html with a newer app.js after an update. API responses set their own no-store.
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_game_not_found(self) -> None:
        self._send_json({"ok": False, "error": "Game not found", "code": "game_not_found"}, HTTPStatus.NOT_FOUND)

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
        if route == "/api/config":
            self._send_json(get_config())
            return
        scoped = _split_game_route(route)
        if scoped is not None and scoped[1] == "state":
            session = self.server.registry.get(scoped[0])
            if session is None:
                self._send_game_not_found()
                return
            view = session.get_view(LOCAL_PLAYER_ID)
            if view is None:
                self._send_json({"ok": False, "error": "You have no seat in this game."}, HTTPStatus.FORBIDDEN)
                return
            self._send_json(view)
            return
        if route.startswith("/api/"):
            self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        super().do_GET()

    def do_POST(self) -> None:
        route = self.path.split("?")[0]
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        registry = self.server.registry
        try:
            if route == "/api/games":
                theme = body.get("theme")
                game_id, _session = registry.create_game(theme if isinstance(theme, str) else None)
                self._send_json({"ok": True, "game_id": game_id}, HTTPStatus.CREATED)
                return

            scoped = _split_game_route(route)
            if scoped is None:
                self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            game_id, action = scoped
            if action != "move" and action not in _EVENT_ROUTES:
                self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            session = registry.get(game_id)
            if session is None:
                self._send_game_not_found()
                return

            if action == "move":
                ok, err = session.validate_human_move(body, LOCAL_PLAYER_ID)
                if not ok:
                    self._send_json({"ok": False, "error": err}, HTTPStatus.BAD_REQUEST)
                    return
                session.submit({"type": "human_move", "player_id": LOCAL_PLAYER_ID, "payload": body})
            else:
                session.submit({"type": _EVENT_ROUTES[action], "payload": body})
            self._send_json({"ok": True})
        except RegistryFullError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str, port: int, registry: GameRegistry) -> GameHTTPServer:
    return GameHTTPServer((host, port), registry)
