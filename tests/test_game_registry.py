import asyncio
import copy
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from game_registry import GameRegistry, RegistryFullError
from game_session import GameSession
import referee_runner as rr
from test_game_session import _asyncio_loop_available


def _fast_factory(_pid: str, _model: str):
    async def call_turn(state: dict, pid: str) -> dict:
        return rr.build_fallback_move(state, pid)

    return call_turn


def _wait_for(predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for condition")
        time.sleep(0.01)


def _human_waiting(session: GameSession) -> bool:
    st = session.committed_state
    return bool(
        st
        and st["phase"] == "awaiting_move"
        and st["players"][st["current_player_idx"]]["id"] == "human"
    )


def _wait_settled(session: GameSession, quiet_s: float = 0.2, timeout_s: float = 5.0) -> None:
    """Wait until the session stops publishing (trailing animation beats follow each commit)."""
    deadline = time.monotonic() + timeout_s
    last = session.get_view("human")["state_version"]
    quiet_since = time.monotonic()
    while time.monotonic() - quiet_since < quiet_s:
        if time.monotonic() > deadline:
            raise AssertionError("Session never settled")
        time.sleep(0.02)
        cur = session.get_view("human")["state_version"]
        if cur != last:
            last, quiet_since = cur, time.monotonic()


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestGameRegistryBookkeeping(unittest.TestCase):
    def test_ids_lookup_touch_reap_and_capacity(self) -> None:
        clock = _FakeClock()
        reg = GameRegistry(max_games=2, idle_ttl_s=100.0, clock=clock)
        a = reg.add_session(GameSession())
        b = reg.add_session(GameSession())
        self.assertNotEqual(a, b)
        self.assertIsNone(reg.get("missing"))

        # Full, and nothing idle yet.
        with self.assertRaises(RegistryFullError):
            reg.add_session(GameSession())

        # Touching `a` keeps it alive; `b` goes idle and is reaped to make room.
        clock.now += 60
        self.assertIsNotNone(reg.get(a))
        clock.now += 60
        c = reg.add_session(GameSession())
        self.assertEqual(set(reg.game_ids()), {a, c})
        self.assertIsNone(reg.get(b))

        self.assertTrue(reg.remove(a))
        self.assertFalse(reg.remove(a))
        self.assertEqual(len(reg), 1)

    def test_create_game_requires_loop(self) -> None:
        with self.assertRaises(RuntimeError):
            GameRegistry().create_game()


class TestGameRegistryConcurrentGames(unittest.TestCase):
    def setUp(self) -> None:
        if not _asyncio_loop_available():
            self.skipTest("asyncio event loop unavailable in this sandbox")
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.registry = GameRegistry(
            lambda session: rr.RefereeController(
                agent_factory=_fast_factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
        )
        self.registry.attach_loop(self.loop)

    def tearDown(self) -> None:
        self.registry.shutdown()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5.0)
        self.loop.close()

    def test_two_games_run_independently(self) -> None:
        gid_a, sa = self.registry.create_game()
        gid_b, sb = self.registry.create_game()
        self.assertNotEqual(gid_a, gid_b)
        self.assertNotEqual(sa.session_id, sb.session_id)

        sa.submit({"type": "new_game", "payload": {"human_name": "Alice"}})
        _wait_for(lambda: _human_waiting(sa))
        # Game B was never started.
        self.assertEqual(sb.get_view("human")["phase"], "lobby")
        self.assertIsNone(sb.committed_state)

        sb.submit({"type": "new_game", "payload": {"human_name": "Bob"}})
        _wait_for(lambda: _human_waiting(sb))
        self.assertEqual(sa.committed_state["players"][0]["name"], "Alice")
        self.assertEqual(sb.committed_state["players"][0]["name"], "Bob")

        # A move in A advances A only.
        _wait_settled(sa)
        _wait_settled(sb)
        b_version = sb.get_view("human")["state_version"]
        b_state = copy.deepcopy(sb.committed_state)
        a_turn = sa.committed_state["turn_number"]
        move = rr.build_fallback_move(sa.committed_state, "human")
        ok, err = sa.validate_human_move(move, "human")
        self.assertTrue(ok, err)
        sa.submit({"type": "human_move", "player_id": "human", "payload": move})
        _wait_for(
            lambda: sa.committed_state["turn_number"] > a_turn
            and (_human_waiting(sa) or sa.committed_state["phase"] in ("round_over", "match_over"))
        )
        _wait_settled(sa)
        self.assertEqual(sb.get_view("human")["state_version"], b_version)
        self.assertEqual(sb.committed_state, b_state)

    def test_crashed_referee_removes_game(self) -> None:
        crash = threading.Event()
        logs: list[str] = []

        class _CrashingController:
            async def run(self, *, stop_event=None, ready_flag=None) -> None:
                ready_flag.set()
                while not crash.is_set():
                    await asyncio.sleep(0.01)
                raise RuntimeError("boom")

        reg = GameRegistry(lambda _session: _CrashingController(), log_fn=logs.append)
        reg.attach_loop(self.loop)
        gid, _session = reg.create_game()
        self.assertIsNotNone(reg.get(gid))

        crash.set()
        _wait_for(lambda: reg.get(gid) is None)
        self.assertTrue(any(gid in m and "boom" in m for m in logs), logs)

    def test_removed_game_is_not_reported_as_crash(self) -> None:
        logs: list[str] = []
        reg = GameRegistry(self.registry.controller_factory, log_fn=logs.append)
        reg.attach_loop(self.loop)
        gid, _session = reg.create_game()
        future = reg._games[gid].future
        reg.remove(gid)
        _wait_for(lambda: future.done())
        reg.shutdown()
        self.assertEqual(logs, [])

    def test_remove_cancels_referee_task(self) -> None:
        gid, session = self.registry.create_game()
        entry_future = self.registry._games[gid].future
        self.assertIsNotNone(entry_future)
        self.assertTrue(self.registry.remove(gid))
        _wait_for(lambda: entry_future.done())
        self.assertTrue(entry_future.cancelled())
        self.assertIsNone(self.registry.get(gid))


if __name__ == "__main__":
    unittest.main()
