#!/usr/bin/env python3
"""
Thread-safe registry of concurrent games, each with its own GameSession and RefereeController.

All referees run as tasks on ONE shared asyncio event loop (owned by the launcher's referee thread);
HTTP handler threads look games up by id and create new ones through this registry.

- Game ids are short URL-safe random strings.
- Every lookup refreshes the game's last-access time; a browser tab polling a game keeps it alive.
- Idle games are reaped when a new game needs room; removing a game cancels its referee task.
- A game whose referee task ends on its own (a crash) is removed, so clients get a 404 and recover
  instead of submitting moves nobody will ever process.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from game_session import GameSession

GAME_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class _Controller(Protocol):
    async def run(
        self,
        *,
        stop_event: asyncio.Event | None = None,
        ready_flag: threading.Event | None = None,
    ) -> None: ...


ControllerFactory = Callable[[GameSession], _Controller]


class RegistryFullError(RuntimeError):
    """Raised when max_games are active and none of them is idle long enough to reap."""


@dataclass
class _GameEntry:
    session: GameSession
    last_access: float
    future: concurrent.futures.Future[Any] | None = field(default=None)


class GameRegistry:
    def __init__(
        self,
        controller_factory: ControllerFactory | None = None,
        *,
        max_games: int = 64,
        idle_ttl_s: float = 6 * 3600.0,
        start_timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.controller_factory = controller_factory
        self.max_games = max_games
        self.idle_ttl_s = idle_ttl_s
        self.start_timeout_s = start_timeout_s
        self._clock = clock
        self.log = log_fn
        self._lock = threading.RLock()
        self._games: dict[str, _GameEntry] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: set[asyncio.Task[Any]] = set()  # touched only on the loop thread

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._loop = loop

    def __len__(self) -> int:
        with self._lock:
            return len(self._games)

    def game_ids(self) -> list[str]:
        with self._lock:
            return list(self._games)

    def _new_id(self) -> str:
        while True:
            gid = secrets.token_urlsafe(6)
            if gid not in self._games:
                return gid

    def _reserve(self, session: GameSession) -> str:
        """Insert a session under a fresh id, reaping idle games first if at capacity."""
        with self._lock:
            if len(self._games) >= self.max_games:
                self.reap_idle()
            if len(self._games) >= self.max_games:
                raise RegistryFullError(f"Too many active games ({self.max_games}); try again later.")
            gid = self._new_id()
            self._games[gid] = _GameEntry(session=session, last_access=self._clock())
            return gid

    def add_session(self, session: GameSession) -> str:
        """Register a session driven by something other than this registry (tests, custom launchers)."""
        return self._reserve(session)

    def create_game(self, theme_id: str | None = None) -> tuple[str, GameSession]:
        """Create a game in the lobby phase and start its referee on the shared loop.

        Blocks (briefly) until the referee has attached its queue, so the caller can submit events
        immediately. Must not be called from the event loop thread itself.
        """
        with self._lock:
            loop = self._loop
        if loop is None or self.controller_factory is None:
            raise RuntimeError("GameRegistry has no event loop / controller factory attached.")

        session = GameSession(theme_id=theme_id)
        gid = self._reserve(session)
        try:
            ctrl = self.controller_factory(session)
            ready = threading.Event()
            future = asyncio.run_coroutine_threadsafe(self._run_referee(ctrl, ready), loop)
            with self._lock:
                entry = self._games.get(gid)
                if entry is None:  # removed concurrently: don't leave an orphaned referee running
                    future.cancel()
                    raise RuntimeError("Game was removed while starting.")
                entry.future = future
            future.add_done_callback(lambda f: self._on_referee_done(gid, f))
            if not ready.wait(timeout=self.start_timeout_s):
                raise RuntimeError("Timed out starting the referee for a new game.")
        except BaseException:
            self.remove(gid)
            raise
        return gid, session

    def _on_referee_done(self, game_id: str, future: concurrent.futures.Future[Any]) -> None:
        """A referee only stops by being cancelled (remove/shutdown); any other ending means it died."""
        if future.cancelled():
            return
        exc = future.exception()
        with self._lock:
            entry = self._games.get(game_id)
            if entry is None or entry.future is not future:
                return
        self.log(f"[Registry] Referee for game {game_id} stopped unexpectedly ({exc!r}); removing the game.")
        self.remove(game_id)

    async def _run_referee(self, ctrl: _Controller, ready: threading.Event) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        try:
            await ctrl.run(ready_flag=ready)
        finally:
            self._tasks.discard(task)

    async def _drain(self) -> None:
        tasks = list(self._tasks)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def get(self, game_id: str) -> GameSession | None:
        """Look up a game and refresh its last-access time."""
        with self._lock:
            entry = self._games.get(game_id)
            if entry is None:
                return None
            entry.last_access = self._clock()
            return entry.session

    def remove(self, game_id: str) -> bool:
        with self._lock:
            entry = self._games.pop(game_id, None)
        if entry is None:
            return False
        if entry.future is not None:
            entry.future.cancel()
        return True

    def reap_idle(self) -> list[str]:
        """Remove every game not accessed within idle_ttl_s; returns the removed ids."""
        now = self._clock()
        with self._lock:
            stale = [gid for gid, e in self._games.items() if now - e.last_access >= self.idle_ttl_s]
        for gid in stale:
            self.remove(gid)
        return stale

    def shutdown(self, timeout_s: float = 5.0) -> None:
        """Remove every game and wait (from a non-loop thread) for their referee tasks to finish."""
        for gid in self.game_ids():
            self.remove(gid)
        with self._lock:
            loop = self._loop
        if loop is None or not loop.is_running():
            return
        try:
            asyncio.run_coroutine_threadsafe(self._drain(), loop).result(timeout=timeout_s)
        except (concurrent.futures.TimeoutError, RuntimeError):
            pass
