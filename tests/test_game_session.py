import asyncio
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine
from game_session import GameSession
import referee_runner as rr

_LOOP_AVAILABLE: bool | None = None


def _asyncio_loop_available(timeout_s: float = 3.0) -> bool:
    """Some sandboxes block the loopback socketpair asyncio needs on Windows; detect that instead of hanging."""
    global _LOOP_AVAILABLE
    if _LOOP_AVAILABLE is None:
        ok = threading.Event()

        def _probe() -> None:
            try:
                asyncio.run(asyncio.sleep(0))
                ok.set()
            except Exception:
                pass

        t = threading.Thread(target=_probe, daemon=True)
        t.start()
        t.join(timeout_s)
        _LOOP_AVAILABLE = ok.is_set()
    return _LOOP_AVAILABLE


async def _wait_until(predicate, timeout_s: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.01)


def _human_waiting(session: GameSession) -> bool:
    cs = session.committed_state
    if cs is None:
        return False
    cur = cs["players"][cs["current_player_idx"]]
    return cur["id"] == "human" and cs["phase"] == "awaiting_move"


class TestPublishedViewIsolation(unittest.TestCase):
    def test_published_view_does_not_share_nested_data_with_live_state(self) -> None:
        session = GameSession()
        state = engine.create_match({}, seed=42)
        engine.advance_until_input(state)
        engine.add_private_note(state["players"][0], state["round"], "first note")
        session.set_live_state(state)
        view = session.publish(state, {"interactive": True}, commit=True)
        notes_before = [n["text"] for n in view["your_private_notes"]]
        log_len_before = len(view["public_log"])

        # The referee keeps mutating the live state after publishing.
        engine.add_private_note(state["players"][0], state["round"], "second note")
        state["public_log"][-1]["text"] = "mutated"
        engine.add_log(state, "later entry")

        self.assertEqual([n["text"] for n in view["your_private_notes"]], notes_before)
        self.assertEqual(len(view["public_log"]), log_len_before)
        self.assertNotEqual(view["public_log"][-1]["text"], "mutated")


def _rule_fields(state: dict) -> dict:
    return {
        "phase": state["phase"],
        "current_player_idx": state["current_player_idx"],
        "deck": list(state["deck"]),
        "hands": [list(p["hand"]) for p in state["players"]],
        "discards": [list(p["discards"]) for p in state["players"]],
        "active": [p["active"] for p in state["players"]],
    }


def _run(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestCommittedStateStaysCurrent(unittest.TestCase):
    def test_committed_state_matches_live_state_during_cpu_turns_and_at_human_input(self) -> None:
        session = GameSession()
        mismatches: list[str] = []
        cpu_calls = {"n": 0}

        def checking_factory(_pid: str, _model: str):
            async def call_turn(state: dict, pid: str) -> dict:
                # `state` is a copy of the live state at the moment the CPU is asked to move.
                cpu_calls["n"] += 1
                if _rule_fields(session.committed_state) != _rule_fields(state):
                    mismatches.append(f"stale committed_state during {pid}'s turn")
                return rr.build_fallback_move(state, pid)

            return call_turn

        for seed in range(1, 4):
            ctrl = rr.RefereeController(
                agent_factory=checking_factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
            _run(ctrl.handle_event({"type": "new_game", "payload": {}}, seed=seed))
            for _ in range(8):
                live = ctrl.state
                self.assertEqual(_rule_fields(session.committed_state), _rule_fields(live), f"seed={seed}")
                if live["phase"] in ("round_over", "match_over"):
                    break
                self.assertEqual(live["players"][live["current_player_idx"]]["id"], "human")
                move = rr.build_fallback_move(live, "human")
                _run(ctrl.handle_event({"type": "human_move", "player_id": "human", "payload": move}))

        self.assertGreater(cpu_calls["n"], 0)
        self.assertEqual(mismatches, [])


class TestRefereeEventLoop(unittest.TestCase):
    def setUp(self) -> None:
        if not _asyncio_loop_available():
            self.skipTest("asyncio event loop unavailable in this environment")

    def test_new_game_cancels_running_cpu_chain_and_dropped_move_reports_error(self) -> None:
        events = {"agent_started": None, "agent_cancelled": False}

        def slow_factory(_pid: str, _model: str):
            async def call_turn(state: dict, pid: str) -> dict:
                events["agent_started"].set()
                try:
                    await asyncio.sleep(30)  # Simulate a CPU that is still thinking
                except asyncio.CancelledError:
                    events["agent_cancelled"] = True
                    raise
                return rr.build_fallback_move(state, pid)

            return call_turn

        async def scenario() -> None:
            events["agent_started"] = asyncio.Event()
            session = GameSession()
            ctrl = rr.RefereeController(
                agent_factory=slow_factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
            stop = asyncio.Event()
            runner = asyncio.create_task(ctrl.run(stop_event=stop))
            try:
                await _wait_until(lambda: session._queue is not None)

                session.submit({"type": "new_game", "payload": {}})
                await _wait_until(lambda: _human_waiting(session))
                first_state = ctrl.state

                # Human plays; the CPU chain starts and the first CPU blocks while "thinking".
                move = rr.build_fallback_move(session.committed_state, "human")
                ok, err = session.validate_human_move(move, "human")
                self.assertTrue(ok, err)
                session.submit({"type": "human_move", "player_id": "human", "payload": move})
                await asyncio.wait_for(events["agent_started"].wait(), timeout=5.0)

                # A human_move that reaches the referee mid-chain is dropped *and* reported.
                version_before = session.get_view("human")["state_version"]
                session.human_move_pending = True
                session.submit({"type": "human_move", "player_id": "human", "payload": move})
                await _wait_until(lambda: session.get_view("human")["state_version"] > version_before)
                self.assertTrue(session.get_view("human")["last_error"])
                self.assertFalse(session.human_move_pending)

                # New game cancels the running chain and publishes a fresh match.
                session.submit({"type": "new_game", "payload": {}})
                await _wait_until(lambda: events["agent_cancelled"])
                await _wait_until(lambda: ctrl.state is not first_state and _human_waiting(session))
                self.assertEqual(session.committed_state["players"][0]["id"], "human")
                self.assertEqual(session.committed_state["round"], 1)
            finally:
                stop.set()
                await asyncio.wait_for(runner, timeout=5.0)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
