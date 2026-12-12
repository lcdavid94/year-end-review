#!/usr/bin/env python3
"""
Local HTTP Server for 《年终述职》 (Year-End Review Card Game).

Games live in a GameRegistry; every per-game route is scoped by game id. The caller's identity comes ONLY
from the `X-Seat-Token` header (issued when creating or joining a game), never from the request body.

- GET  /api/config                     themes + card catalog, and the public base URL for invite links
- POST /api/games                      create a game; the creator holds the host seat
                                       -> {"game_id", "token", "player_id"}
- GET  /api/games/<id>/state           the caller's own view (+ "seats", "me"); without a seat: a "join" view
- POST /api/games/<id>/join            {"name"} take the first open seat (lobby only) -> {"token", "player_id"}
- POST /api/games/<id>/seats           host only, lobby only: {"index", "kind"?, "name"?, "model"?} or {"count"} (3-6 players)
- POST /api/games/<id>/fill-ai         host only, lobby only: put an AI in every seat still open
- POST /api/games/<id>/reissue         host only, any time: {"index"} revoke a friend's token so the next
                                       visitor to join takes that seat over (same player, same cards)
- POST /api/games/<id>/move            the caller's move; validated synchronously, 400 on rejection
- POST /api/games/<id>/new-game|next-round|lobby
                                       host only; submitted to that game's referee asyncio.Queue
Unknown game ids return 404 {"code": "game_not_found"}; missing/invalid seats 403; seat conflicts 409.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import themes
from game_registry import GAME_ID_RE, GameRegistry, RegistryFullError
from game_session import GameSession, SeatError

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"

TOKEN_HEADER = "X-Seat-Token"
_HOST_ACTIONS = {"seats", "fill-ai", "reissue", "new-game", "next-round", "lobby"}
_POST_ACTIONS = _HOST_ACTIONS | {"join", "move"}
_EVENT_ROUTES = {
    "new-game": "new_game",
    "next-round": "next_round",
    "lobby": "return_lobby",
}


def get_config(public_url: str | None = None) -> dict[str, Any]:
    return {
        "default_theme": themes.DEFAULT_THEME,
        "themes": themes.get_all_themes_payload(),
        # Base URL friends can reach (e.g. a tunnel); None means "use the address the page was opened at".
        "public_url": public_url,
    }


class GameHTTPServer(ThreadingHTTPServer):
    def __init__(
        self, server_address: tuple[str, int], registry: GameRegistry, public_url: str | None = None
    ) -> None:
        self.registry = registry
        self.public_url = public_url.rstrip("/") if public_url else None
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

    def _token(self) -> str | None:
        return self.headers.get(TOKEN_HEADER) or None

    def _send_forbidden(self, error: str) -> None:
        self._send_json({"ok": False, "error": error, "code": "forbidden"}, HTTPStatus.FORBIDDEN)

    def _state_payload(self, session: GameSession) -> dict[str, Any]:
        return session.state_payload(self._token())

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
            self._send_json(get_config(getattr(self.server, "public_url", None)))
            return
        scoped = _split_game_route(route)
        if scoped is not None and scoped[1] == "state":
            session = self.server.registry.get(scoped[0])
            if session is None:
                self._send_game_not_found()
                return
            self._send_json(self._state_payload(session))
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
                game_id, session = registry.create_game(theme if isinstance(theme, str) else None)
                if body.get("name"):
                    session.configure_seat(0, name=body.get("name"))
                self._send_json(
                    {"ok": True, "game_id": game_id, "token": session.host_token, "player_id": session.seats[0]["id"]},
                    HTTPStatus.CREATED,
                )
                return

            scoped = _split_game_route(route)
            if scoped is None:
                self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            game_id, action = scoped
            if action not in _POST_ACTIONS:
                self._send_json({"ok": False, "error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            session = registry.get(game_id)
            if session is None:
                self._send_game_not_found()
                return

            if action == "join":
                token, player_id = session.join(body.get("name"))
                self._send_json({"ok": True, "token": token, "player_id": player_id})
                return

            token = self._token()
            player_id = session.player_id_for_token(token)
            if player_id is None:
                self._send_forbidden("You have no seat in this game.")
                return
            if action in _HOST_ACTIONS and not session.is_host_token(token):
                self._send_forbidden("Only the host can do that.")
                return

            if action == "move":
                ok, err = session.validate_human_move(body, player_id)
                if not ok:
                    self._send_json({"ok": False, "error": err}, HTTPStatus.BAD_REQUEST)
                    return
                session.submit({"type": "human_move", "player_id": player_id, "payload": body})
            elif action == "seats":
                if "count" in body:
                    session.set_player_count(body.get("count"))
                else:
                    session.configure_seat(body.get("index"), body.get("kind"), body.get("name"), body.get("model"))
            elif action == "fill-ai":
                session.fill_open_seats_with_ai()
            elif action == "reissue":
                session.reissue_seat(body.get("index"))
            elif action == "new-game":
                config = session.begin_match(
                    body.get("theme"),
                    body.get("sanity_check_stop_on_insane", True),
                    shuffle_seats=body.get("shuffle_seats", True),
                    random_start=body.get("random_start", True),
                )
                session.submit({"type": "new_game", "payload": config})
            else:
                session.submit({"type": _EVENT_ROUTES[action], "payload": body})
            self._send_json({"ok": True})
        except SeatError as exc:
            self._send_json({"ok": False, "error": str(exc), "code": "seat_conflict"}, HTTPStatus.CONFLICT)
        except RegistryFullError as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def make_server(host: str, port: int, registry: GameRegistry, public_url: str | None = None) -> GameHTTPServer:
    return GameHTTPServer((host, port), registry, public_url)
