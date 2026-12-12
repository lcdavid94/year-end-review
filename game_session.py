#!/usr/bin/env python3
"""
Thread-safe in-memory session bridge between the HTTP server thread and the asyncio referee thread.

Guarantees:
- Monotonic `state_version` + per-launch `session_id` (no wall-clock races).
- Immutable published view snapshots (readers never see half-mutated dicts), one per human player:
  each is built with engine.build_player_view(state, player_id) and the beat's presentation resolved
  for that player, so no player's view ever carries another player's private information.
- `committed_state` is updated ONLY on `commit=True` (never overwritten by animation previews).
- Synchronous human-move validation under the lock so HTTP POST /api/move returns 400 immediately
  on illegal moves without blocking on CPU animations.
- Seats (online play): engine.MIN_SEATS..MAX_SEATS seats (DEFAULT_SEATS to start, the host picks the
  count) in turn order; seat 0 is the host, the others start open for friends to join, and the host can
  put an AI in any of them. Tables bigger than engine.NN_MAX_SEATS play their AI seats with the rule bot. Each human seat owns a
  secret token; the HTTP layer resolves the caller's player id from that token only. Seats can be
  configured and joined only in the lobby, and are locked from the moment a match start is accepted
  (`begin_match`) until the table returns to the lobby, so the running match and the seats always agree.
  Every change bumps `state_version` so all browsers re-render.
- Presence: a seat is "online" while its holder keeps polling (seen within ONLINE_WINDOW_S). The host can
  reissue an offline friend's seat at any time, even mid-match: its token is revoked and the next visitor
  to join takes the seat over as the same player (same id, name and cards).
"""

from __future__ import annotations

import asyncio
import copy
import hmac
import secrets
import threading
import time
import uuid
from typing import Any

import engine
import presentation as presentation_mod
import themes


AI_MODELS = ("nn_easy", "nn_medium", "nn_hard")
MAX_NAME_LEN = 24
ONLINE_WINDOW_S = 10.0  # browsers poll every 250 ms; this many seconds of silence means "offline"


class SeatError(ValueError):
    """A seat operation that is not allowed right now (no open seat, not in the lobby, bad input)."""


def _clean_name(name: Any, fallback: str) -> str:
    text = str(name or "").strip()[:MAX_NAME_LEN]
    return text or fallback


class GameSession:
    def __init__(self, theme_id: str | None = None) -> None:
        self.lock = threading.RLock()
        self.session_id: str = uuid.uuid4().hex
        self.version: int = 0
        self.committed_state: dict[str, Any] | None = None
        self.view: dict[str, Any] = {}  # lobby view, or the first human's view during a match
        self.views: dict[str, dict[str, Any]] = {}  # player_id -> view, during a match
        self.human_move_pending: bool = False
        self._live_state: dict[str, Any] | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[dict[str, Any]] | None = None

        self.theme_id = themes.normalize_theme(theme_id)
        meta = themes.load_theme(self.theme_id)["meta"]
        self._default_ai_names = {i: c["name"] for i, c in enumerate(meta["default_cpus"], start=1)}
        self._seats_locked = False  # True from an accepted match start until the next lobby
        self.clock = time.monotonic  # replaceable in tests
        self._last_seen: dict[str, float] = {}  # player_id -> last poll time
        self.seats: list[dict[str, Any]] = [
            {
                "id": "p1",
                "kind": "human",
                "name": meta["default_human_name"],
                "model": None,
                "token": secrets.token_urlsafe(18),
                "reclaimable": False,
            }
        ]
        self._last_seen["p1"] = self.clock()
        for _ in range(engine.DEFAULT_SEATS - 1):
            self.seats.append(self._open_seat(len(self.seats)))

        self.publish_lobby(theme_id=theme_id)

    # ---- Seats & tokens -------------------------------------------------------------------------

    @property
    def host_token(self) -> str:
        return self.seats[0]["token"]

    def _seat_for_token(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        for seat in self.seats:
            if seat["token"] and hmac.compare_digest(seat["token"], token):
                return seat
        return None

    def player_id_for_token(self, token: str | None) -> str | None:
        with self.lock:
            seat = self._seat_for_token(token)
            return seat["id"] if seat else None

    def is_host_token(self, token: str | None) -> bool:
        with self.lock:
            return self._seat_for_token(token) is self.seats[0]

    def public_seats(self) -> list[dict[str, Any]]:
        """Seat list safe to show anyone (never includes tokens)."""
        with self.lock:
            now = self.clock()
            return [
                {
                    "index": i,
                    "id": s["id"],
                    "kind": s["kind"],
                    "name": s["name"],
                    "model": s["model"],
                    "is_host": i == 0,
                    "reclaimable": s["reclaimable"],
                    "online": self._is_online(s, now),
                }
                for i, s in enumerate(self.seats)
            ]

    def _is_online(self, seat: dict[str, Any], now: float) -> bool:
        if seat["kind"] == "ai":
            return True
        if seat["kind"] != "human" or not seat["token"]:
            return False
        return now - self._last_seen.get(seat["id"], float("-inf")) < ONLINE_WINDOW_S

    def state_payload(self, token: str | None) -> dict[str, Any]:
        """Everything GET /state returns for the holder of `token`, read under one lock so the seats,
        the view and `me` always come from the same moment.

        Without a seat (or, defensively, with a seat the running match doesn't include) the caller gets
        only what's needed to offer joining, never a player's view.
        """
        with self.lock:
            seat = self._seat_for_token(token)
            if seat:
                self._last_seen[seat["id"]] = self.clock()  # polling is what keeps a seat "online"
            seats = self.public_seats()
            view = self.get_view(seat["id"]) if seat else None
            if view is None:
                lobby = self.view.get("phase") == "lobby"
                can_take_open = lobby and not self._seats_locked and any(s["kind"] == "open" for s in seats)
                return {
                    "phase": "join",
                    "joinable": can_take_open or any(s["reclaimable"] for s in seats),
                    "reclaim_name": next((s["name"] for s in seats if s["reclaimable"]), None),
                    "match_running": not lobby,
                    "theme": self.theme_id,
                    "session_id": self.session_id,
                    "state_version": self.version,
                    "seats": seats,
                    "me": None,
                }
            return dict(view, seats=seats, me={"player_id": seat["id"], "is_host": seat is self.seats[0]})

    def in_lobby(self) -> bool:
        with self.lock:
            return self.view.get("phase") == "lobby"

    def _require_lobby(self) -> None:
        if self.view.get("phase") != "lobby" or self._seats_locked:
            raise SeatError("Seats can only be changed in the lobby, before the match starts.")

    @staticmethod
    def _open_seat(index: int) -> dict[str, Any]:
        return {"id": f"p{index + 1}", "kind": "open", "name": "", "model": None, "token": None, "reclaimable": False}

    def set_player_count(self, count: Any) -> None:
        """Host-only (enforced by the caller): grow or shrink the table. New seats start open; removing a
        seat removes whoever sat there (a friend's token stops working)."""
        with self.lock:
            self._require_lobby()
            if isinstance(count, bool) or not isinstance(count, int) or not engine.MIN_SEATS <= count <= engine.MAX_SEATS:
                raise SeatError(f"A table has {engine.MIN_SEATS}-{engine.MAX_SEATS} players.")
            while len(self.seats) > count:
                self._last_seen.pop(self.seats.pop()["id"], None)
            while len(self.seats) < count:
                self.seats.append(self._open_seat(len(self.seats)))
            self._bump_lobby()

    def _fallback_name(self, index: int) -> str:
        return themes.t(self.theme_id, "default_player_name", n=index + 1)

    def _bump_lobby(self) -> None:
        """Republish the lobby view under a new version so every browser sees the seat change."""
        self.version += 1
        self.view = dict(self.view, state_version=self.version)

    def _bump_seat_change(self) -> None:
        """A seat changed hands. In the lobby, republish the lobby view; mid-match, only advance the
        version that join screens report, so visitors see a seat open up (or get taken) while seated
        players' views, which carry their own version, don't re-render or replay animations."""
        if self.view.get("phase") == "lobby":
            self._bump_lobby()
        else:
            self.version += 1

    def join(self, name: Any) -> tuple[str, str]:
        """Take over a reissued seat (any time, even mid-match), else the first open seat (lobby only).

        Returns (token, player_id). A reissued seat keeps its player id and name, so the running match
        simply continues with its new holder.
        """
        with self.lock:
            for seat in self.seats:
                if seat["reclaimable"]:
                    seat.update(token=secrets.token_urlsafe(18), reclaimable=False)
                    self._last_seen[seat["id"]] = self.clock()
                    self._bump_seat_change()
                    return seat["token"], seat["id"]
            self._require_lobby()
            for i, seat in enumerate(self.seats):
                if seat["kind"] == "open":
                    seat.update(kind="human", name=_clean_name(name, self._fallback_name(i)), model=None,
                                token=secrets.token_urlsafe(18))
                    self._last_seen[seat["id"]] = self.clock()
                    self._bump_lobby()
                    return seat["token"], seat["id"]
            raise SeatError("No open seats left in this game.")

    def reissue_seat(self, index: Any) -> None:
        """Host-only (enforced by the caller): revoke a friend's token so someone can take their seat over.

        Allowed mid-match: the seat stays a human seat with the same id, so the match is unaffected; it
        just waits until the seat is taken over.
        """
        with self.lock:
            if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index < len(self.seats):
                raise SeatError("Only a friend's seat can be reissued.")
            seat = self.seats[index]
            if seat["kind"] != "human":
                raise SeatError("Only a friend's seat can be reissued.")
            seat.update(token=None, reclaimable=True)
            self._last_seen.pop(seat["id"], None)
            self._bump_seat_change()

    def configure_seat(self, index: Any, kind: Any = None, name: Any = None, model: Any = None) -> None:
        """Host-only (enforced by the caller): rename a seat, or switch seats 2+ between AI and open.

        Switching a joined friend's seat to AI or open removes them (their token stops working).
        """
        with self.lock:
            self._require_lobby()
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self.seats):
                raise SeatError("Unknown seat.")
            seat = self.seats[index]
            if index == 0:
                if kind not in (None, "human"):
                    raise SeatError("The host seat is always the host.")
            elif kind is not None:
                if kind not in ("ai", "open"):
                    raise SeatError("A seat can only be set to AI or open.")
                if kind != seat["kind"]:
                    seat["token"] = None
                    seat["reclaimable"] = False
                    seat["kind"] = kind
                    seat["model"] = "nn_easy" if kind == "ai" else None
                    if kind == "ai":
                        fallback_ai = themes.t(self.theme_id, "default_ai_name", n=index + 1)
                        seat["name"] = self._default_ai_names.get(index, fallback_ai)
                    else:
                        seat["name"] = ""
            if model is not None:
                if seat["kind"] != "ai" or model not in AI_MODELS:
                    raise SeatError("Invalid AI difficulty.")
                seat["model"] = model
            if name is not None and seat["kind"] in ("human", "ai"):
                seat["name"] = _clean_name(name, seat["name"] or self._fallback_name(index))
            self._bump_lobby()

    def begin_match(
        self,
        theme: Any = None,
        sanity_check_stop_on_insane: Any = True,
        shuffle_seats: Any = True,
        random_start: Any = True,
    ) -> dict[str, Any]:
        """Accept a match start: build its config and lock the seats until the table returns to the lobby.

        Without the lock, a seat could change between this moment and the referee publishing the match
        (removing a friend whose seat the match still expects, or seating someone the match treats as AI).
        Starting again while locked (a restart) is fine: the seats are unchanged.
        """
        with self.lock:
            config = self.match_config(theme, sanity_check_stop_on_insane, shuffle_seats, random_start)
            self._seats_locked = True
            return config

    def fill_open_seats_with_ai(self) -> None:
        """Host-only (enforced by the caller): put the theme's default AI in every seat still open."""
        with self.lock:
            self._require_lobby()
            for index, seat in enumerate(self.seats):
                if seat["kind"] == "open":
                    fallback_ai = themes.t(self.theme_id, "default_ai_name", n=index + 1)
                    seat.update(kind="ai", name=self._default_ai_names.get(index, fallback_ai), model="nn_easy",
                                token=None, reclaimable=False)
            self._bump_lobby()

    def match_config(
        self,
        theme: Any = None,
        sanity_check_stop_on_insane: Any = True,
        shuffle_seats: Any = True,
        random_start: Any = True,
    ) -> dict[str, Any]:
        """Build engine.create_match's config from the seats; refuses while a seat is still open.

        By default the turn order is shuffled and the first player is random; the host can turn either off.
        """
        with self.lock:
            waiting = [i + 1 for i, s in enumerate(self.seats) if s["kind"] == "open"]
            if waiting:
                raise SeatError(f"Waiting for players to join seat(s) {', '.join(map(str, waiting))}.")
            # The neural network only knows four seats; bigger tables play every AI seat with the rule bot.
            rule_only = len(self.seats) > engine.NN_MAX_SEATS
            return {
                "theme": theme,
                "sanity_check_stop_on_insane": bool(sanity_check_stop_on_insane),
                "shuffle_seats": bool(shuffle_seats),
                "random_start": bool(random_start),
                "seats": [
                    {
                        "id": s["id"],
                        "name": s["name"],
                        "is_human": s["kind"] == "human",
                        "model": "rule" if rule_only and s["kind"] == "ai" else s["model"],
                    }
                    for s in self.seats
                ],
            }

    def attach_loop(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self.lock:
            self._loop = loop
            self._queue = queue

    def set_live_state(self, state: dict[str, Any] | None) -> None:
        with self.lock:
            self._live_state = state

    def publish_lobby(self, theme_id: str | None = None) -> dict[str, Any]:
        tid = themes.normalize_theme(theme_id)
        with self.lock:
            self.theme_id = tid
            self.version += 1
            self.committed_state = None
            self._live_state = None
            self.human_move_pending = False
            self._seats_locked = False
            # A seat reopened mid-match that nobody took over becomes a normal open seat in the lobby,
            # so the "can't start while a seat is open" rule covers it.
            for seat in self.seats:
                if seat["reclaimable"]:
                    seat.update(kind="open", name="", model=None, token=None, reclaimable=False)
            view: dict[str, Any] = {
                "phase": "lobby",
                "theme": tid,
                "status_banner": themes.t(tid, "lobby_banner"),
                "session_id": self.session_id,
                "state_version": self.version,
                "last_error": None,
            }
            self.view = view
            self.views = {}
            return view

    def publish(
        self,
        state: dict[str, Any],
        presentation: dict[str, Any] | None = None,
        *,
        commit: bool = False,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if commit:
                if self._live_state is not None:
                    assert state is self._live_state, (
                        "GameSession.publish(commit=True) must be called with the referee's live state, "
                        "not a preview copy."
                    )
                self.committed_state = copy.deepcopy(state)
            self.version += 1
            views: dict[str, dict[str, Any]] = {}
            prev_pres = state.get("presentation")
            try:
                for p in state["players"]:
                    if not p["is_human"]:
                        continue
                    state["presentation"] = presentation_mod.resolve_for_viewer(presentation, p["id"])
                    # build_player_view shares nested lists/dicts (notes, log entries, round result) with
                    # the state; deep-copy so the HTTP thread never serializes data the referee mutates later.
                    view = copy.deepcopy(engine.build_player_view(state, p["id"]))
                    view["session_id"] = self.session_id
                    view["state_version"] = self.version
                    view["last_error"] = last_error
                    views[p["id"]] = view
            finally:
                state["presentation"] = prev_pres
            self.views = views
            self.view = next(iter(views.values()), self.view)
            return self.view

    def commit_state(self, state: dict[str, Any]) -> None:
        """Record the referee's live state as authoritative without publishing a new view.

        Called after every engine transition so `validate_human_move` never checks moves against
        a state that is several CPU turns old while animations are still playing.
        """
        with self.lock:
            if self._live_state is not None:
                assert state is self._live_state, "commit_state() must be called with the referee's live state."
            self.committed_state = copy.deepcopy(state)

    def publish_error(self, error_msg: str, player_id: str | None = None) -> dict[str, Any]:
        """Bump the version for everyone; show `error_msg` to `player_id` only (or to all if None)."""
        with self.lock:
            self.version += 1
            self.human_move_pending = False

            def _bump(view: dict[str, Any], show: bool) -> dict[str, Any]:
                nv = dict(view)
                nv["session_id"] = self.session_id
                nv["state_version"] = self.version
                nv["last_error"] = error_msg if show else None
                return nv

            self.views = {pid: _bump(v, player_id in (None, pid)) for pid, v in self.views.items()}
            if self.views:
                self.view = next(iter(self.views.values()))
            else:
                self.view = _bump(self.view, True)
            return self.view

    def get_view(self, viewer_id: str) -> dict[str, Any] | None:
        """The view for `viewer_id`: the lobby view between matches; during a match, that player's own
        view, or None if they have no seat. There is deliberately no default viewer."""
        with self.lock:
            if not self.views:
                return self.view
            return self.views.get(viewer_id)

    def clear_human_move_pending(self) -> None:
        with self.lock:
            self.human_move_pending = False

    def validate_human_move(self, move: dict[str, Any], player_id: str) -> tuple[bool, str | None]:
        """Validate `player_id`'s move against `committed_state` under the lock.

        Sets `human_move_pending = True` on success to prevent double-submits.
        """
        with self.lock:
            if self.committed_state is None:
                return False, "No active match."
            cur = self.committed_state["players"][self.committed_state["current_player_idx"]]
            if cur["id"] != player_id or not cur["is_human"]:
                return False, "It is not your turn."
            if self.human_move_pending:
                return False, "A move is already being processed."
            if self.committed_state["phase"] not in (
                "awaiting_move",
                "awaiting_rlyeh_decision",
                "awaiting_tillinghast_redistribute",
            ):
                return False, f"Cannot submit a move in phase '{self.committed_state['phase']}'."

            probe = copy.deepcopy(self.committed_state)
            res = engine.apply_move(probe, player_id, move)
            if not res.get("ok"):
                return False, res.get("error", "Illegal move.")

            self.human_move_pending = True
            return True, None

    def submit(self, event: dict[str, Any]) -> None:
        with self.lock:
            loop = self._loop
            queue = self._queue
        if loop is None or queue is None:
            raise RuntimeError("Referee event loop is not attached to GameSession.")
        loop.call_soon_threadsafe(queue.put_nowait, event)
