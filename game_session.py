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
"""

from __future__ import annotations

import asyncio
import copy
import threading
import uuid
from typing import Any

import engine
import presentation as presentation_mod
import themes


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

        self.publish_lobby(theme_id=theme_id)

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
            self.version += 1
            self.committed_state = None
            self._live_state = None
            self.human_move_pending = False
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
