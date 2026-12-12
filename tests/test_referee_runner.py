import copy
import io
import json
import unittest

import engine
from game_session import GameSession
import referee_runner as rr
from game_registry import GameRegistry
from server import GameHTTPHandler


def _run(coro):
    """Run a pure-Python coroutine without opening an OS socketpair event loop."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class TestGameSession(unittest.TestCase):
    def test_version_is_monotonic_and_views_are_immutable_snapshots(self) -> None:
        session = GameSession()
        v1 = session.get_view("human")
        self.assertEqual(v1["phase"], "lobby")
        self.assertEqual(v1["state_version"], 1)

        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        engine.advance_until_input(state)
        session.set_live_state(state)
        v2 = session.publish(state, {"interactive": True}, commit=True)
        self.assertEqual(v2["state_version"], 2)
        self.assertIsNot(v1, v2)
        self.assertEqual(v1["state_version"], 1)  # previous snapshot untouched

        v3 = session.publish_error("Bad move")
        self.assertEqual(v3["state_version"], 3)
        self.assertEqual(v3["last_error"], "Bad move")
        self.assertIsNone(v2["last_error"])

    def test_preview_publish_does_not_overwrite_committed_state(self) -> None:
        session = GameSession()
        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["the_urchin", "the_boxer"]
        session.set_live_state(state)
        session.publish(state, {"interactive": True}, commit=True)

        # Publish a preview copy with a mutated human hand (commit=False)
        preview = copy.deepcopy(state)
        preview["players"][0]["hand"] = ["the_fed"]
        session.publish(preview, {"interactive": False}, commit=False)

        # Validation must still validate against committed_state (the_urchin is legal, the_fed is NOT)
        ok_bad, _ = session.validate_human_move({"card_id": "the_fed", "mode": "sane", "target": "cpu-1"}, "human")
        self.assertFalse(ok_bad)
        ok_good, err = session.validate_human_move({"card_id": "the_urchin", "mode": "sane"}, "human")
        self.assertTrue(ok_good, f"Expected legal move against committed_state, got {err}")

        # Double-submit while pending must be rejected
        ok_dup, err_dup = session.validate_human_move({"card_id": "the_urchin", "mode": "sane"}, "human")
        self.assertFalse(ok_dup)
        self.assertIn("already", (err_dup or "").lower())


class TestRefereeRunner(unittest.TestCase):
    def _make_controller(self, agent_factory) -> rr.RefereeController:
        session = GameSession()
        return rr.RefereeController(
            agent_factory=agent_factory,
            session=session,
            log_fn=lambda _msg: None,
            cpu_timeout_s=None,
            pace_scale=0.0,
        )

    def _assert_committed_matches_live(self, ctrl: rr.RefereeController) -> None:
        self.assertIsNotNone(ctrl.state)
        self.assertEqual(ctrl.session.committed_state, ctrl.state)

    def test_new_game_spawns_cpus_and_preserves_privacy(self) -> None:
        spawned: list[tuple[str, str]] = []

        def factory(player_id: str, model: str):
            spawned.append((player_id, model))

            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        resp = _run(
            ctrl.handle_event(
                {
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=42,
            )
        )

        self.assertEqual(len(spawned), 3)
        self.assertEqual(resp["awaiting"], "human")
        hv = ctrl.session.get_view("human")
        self.assertEqual(hv["round"], 1)
        for p in hv["players"]:
            if p["id"] != "human" and hv["phase"] not in ("round_over", "match_over"):
                self.assertNotIn("hand", p)
        self._assert_committed_matches_live(ctrl)

    def test_human_move_drives_round_forward_and_commits_state(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=7,
            )
        )

        hv = ctrl.session.get_view("human")
        if hv["phase"] == "awaiting_move" and hv["is_your_turn"]:
            legal = hv["legal_moves"][0]
            human_move = {
                "card_id": legal["card_id"],
                "mode": legal["mode"],
                "target": legal["valid_targets"][0] if legal["valid_targets"] else None,
                "guess": legal["guess_options"][0] if legal["guess_options"] else None,
            }
            resp = _run(ctrl.handle_event({"type": "human_move", "player_id": "human", "payload": human_move}))
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["awaiting"], "human")
            self._assert_committed_matches_live(ctrl)

    def test_rejected_human_move_bumps_version_and_sets_last_error(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=7,
            )
        )
        ver_before = ctrl.session.get_view("human")["state_version"]
        res = _run(ctrl.handle_event({"type": "human_move", "player_id": "human", "payload": {"card_id": "nonexistent", "mode": "sane"}}))
        self.assertFalse(res["ok"])
        view_after = ctrl.session.get_view("human")
        self.assertGreater(view_after["state_version"], ver_before)
        self.assertTrue(view_after["last_error"])
        self.assertFalse(ctrl.session.human_move_pending)

    def test_never_auto_advances_round_over(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=11,
            )
        )

        assert ctrl.state is not None
        engine.resolve_round_end(ctrl.state, "Test round end", forced_winner_id="human")

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["phase"], "round_over")
        self.assertEqual(resp["awaiting"], "human")
        self.assertEqual(resp["round"], 1)
        self._assert_committed_matches_live(ctrl)

        resp2 = _run(ctrl.handle_event({"type": "next_round", "payload": {}}))
        self.assertEqual(resp2["round"], 2)
        self.assertEqual(resp2["awaiting"], "human")
        self._assert_committed_matches_live(ctrl)

    def test_return_lobby_clears_cpus_and_resets_view(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        _run(
            ctrl.handle_event(
                {
                    "type": "new_game",
                    "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS},
                },
                seed=5,
            )
        )
        self.assertEqual(len(ctrl.cpu_agents), 3)

        resp = _run(ctrl.handle_event({"type": "return_lobby", "payload": {}}))
        self.assertEqual(resp["phase"], "lobby")
        self.assertEqual(len(ctrl.cpu_agents), 0)
        self.assertEqual(ctrl.session.get_view("human")["phase"], "lobby")
        self.assertIsNone(ctrl.session.committed_state)

    def test_illegal_move_falls_back_cleanly(self) -> None:
        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return {"card_id": "nonexistent_card", "mode": "sane", "target": None, "guess": None}

            return call_turn

        ctrl = self._make_controller(factory)
        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=3)
        state["starting_player_idx"] = 1
        state["current_player_idx"] = 1
        state["phase"] = "turn_start"
        engine.advance_until_input(state)
        ctrl._set_state(state)
        ctrl._spawn_all_cpus(state)

        resp = _run(ctrl.drive_cpu_turns())
        self.assertEqual(resp["awaiting"], "human")
        self._assert_committed_matches_live(ctrl)

    def test_build_fallback_move_all_phases(self) -> None:
        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_rlyeh_decision"
        rlyeh_mv = rr.build_fallback_move(state, "human")
        self.assertIs(rlyeh_mv["end_round"], False)

        state["phase"] = "awaiting_tillinghast_redistribute"
        state["pending_tillinghast"] = {
            "targets": [{"player_id": "cpu-2"}, {"player_id": "cpu-3"}],
            "pool": ["the_fed", "investigators", "the_sailor"],
        }
        till_mv = rr.build_fallback_move(state, "human")
        self.assertEqual(till_mv["assignments"], {"cpu-2": "the_fed", "cpu-3": "investigators"})

        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["the_dilettante", "investigators"]
        move_mv = rr.build_fallback_move(state, "human")
        self.assertEqual(move_mv["card_id"], "investigators")
        self.assertEqual(move_mv["guess"], 5)

    def test_paced_targeted_move_publishes_exact_target_highlight_and_dialogs(self) -> None:
        published_beats: list[dict] = []

        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        orig_publish = ctrl._publish_beat

        def spy_publish(state, presentation, *, commit=False, last_error=None):
            published_beats.append(dict(presentation or {}))
            return orig_publish(state, presentation, commit=commit, last_error=last_error)

        ctrl._publish_beat = spy_publish  # type: ignore[method-assign]

        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state["starting_player_idx"] = 0
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["investigators", "the_musician"]
        state["players"][3]["hand"] = ["the_boxer"]
        ctrl._set_state(state)
        ctrl._spawn_all_cpus(state)

        res = _run(
            ctrl._apply_move_paced(
                state,
                "human",
                {"card_id": "investigators", "mode": "sane", "target": "cpu-3", "guess": 3},
            )
        )
        self.assertTrue(res["ok"])
        target_beats = [b for b in published_beats if b.get("target_highlight_id") is not None]
        self.assertGreaterEqual(len(target_beats), 2)
        for b in target_beats:
            self.assertEqual(b["target_highlight_id"], "cpu-3")
        self.assertTrue(any((b.get("seat_dialogs") or {}).get("human", {}).get("kind") == "ask" for b in target_beats))
        self.assertTrue(any((b.get("seat_dialogs") or {}).get("cpu-3", {}).get("kind") == "yes" for b in target_beats))

    def test_cpu_vs_cpu_peek_and_compare_never_leak_hidden_cards_in_views(self) -> None:
        published_views: list[dict] = []

        def factory(player_id: str, model: str):
            async def call_turn(state: dict, pid: str):
                return rr.build_fallback_move(state, pid)

            return call_turn

        ctrl = self._make_controller(factory)
        orig_pub = ctrl.session.publish

        def spy_pub(state, pres=None, *, commit=False, last_error=None):
            v = orig_pub(state, pres, commit=commit, last_error=last_error)
            published_views.append(v)
            return v

        ctrl.session.publish = spy_pub  # type: ignore[method-assign]

        # 1. CPU-1 peeks at CPU-2 holding cthulhu (辞职信)
        state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state["current_player_idx"] = 1
        state["phase"] = "awaiting_move"
        state["players"][1]["hand"] = ["the_fed", "the_urchin"]
        state["players"][2]["hand"] = ["cthulhu"]
        ctrl._set_state(state)
        ctrl._spawn_all_cpus(state)

        res = _run(ctrl._apply_move_paced(state, "cpu-1", {"card_id": "the_fed", "mode": "sane", "target": "cpu-2"}))
        self.assertTrue(res["ok"])
        for v in published_views:
            dialogs = (v.get("presentation") or {}).get("seat_dialogs") or {}
            for d in dialogs.values():
                self.assertNotIn("辞职信", d.get("text", ""))
            for p in v["players"]:
                if p["id"] != "human":
                    self.assertNotIn("hand", p)

        # 2. CPU-1 compares with CPU-2 (tie: both hold the_boxer -> neither eliminated -> neither card leaked!)
        published_views.clear()
        state2 = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=42)
        state2["current_player_idx"] = 1
        state2["phase"] = "awaiting_move"
        state2["players"][1]["hand"] = ["the_boxer", "the_sailor"]
        state2["players"][2]["hand"] = ["the_sailor"]
        ctrl._set_state(state2)
        res2 = _run(ctrl._apply_move_paced(state2, "cpu-1", {"card_id": "the_boxer", "mode": "sane", "target": "cpu-2"}))
        self.assertTrue(res2["ok"])
        for v in published_views:
            dialogs = (v.get("presentation") or {}).get("seat_dialogs") or {}
            for d in dialogs.values():
                self.assertNotIn("HR", d.get("text", ""))

    def test_structured_events_emitted_for_sanity_immune_compare_and_stowaway(self) -> None:
        # Sanity fail emits sanity_check -> sanity_flip -> sanity_result(passed=False) -> eliminated
        s1 = engine.create_match({}, seed=42)
        s1["players"][0]["discards"] = ["cultists"]
        s1["deck"].append("deep_one")
        r1 = engine.start_turn(s1)
        kinds1 = [e["event"] for e in r1["events"]]
        self.assertIn("sanity_check", kinds1)
        self.assertIn("sanity_flip", kinds1)
        self.assertIn("sanity_result", kinds1)
        self.assertIn("eliminated", kinds1)

        # Immune save on Card 1 hit emits guess_result(hit=True) + immune_saved (NOT eliminated)
        s2 = engine.create_match({}, seed=42)
        s2["current_player_idx"] = 0
        s2["phase"] = "awaiting_move"
        s2["players"][0]["hand"] = ["investigators", "the_fed"]
        s2["players"][1]["hand"] = ["the_boxer"]
        s2["players"][1]["elimination_immune"] = True
        r2 = engine.apply_move(s2, "human", {"card_id": "investigators", "mode": "sane", "target": "cpu-1", "guess": 3})
        kinds2 = [e["event"] for e in r2["events"]]
        self.assertIn("guess_result", kinds2)
        self.assertIn("immune_saved", kinds2)
        self.assertNotIn("eliminated", kinds2)

        # Stowaway insane emits steal + eggs_given
        s3 = engine.create_match({}, seed=42)
        s3["current_player_idx"] = 0
        s3["phase"] = "awaiting_move"
        s3["players"][0]["discards"] = ["cultists"]
        s3["players"][0]["hand"] = ["stowaway", "the_fed"]
        s3["players"][1]["hand"] = ["the_sailor"]
        r3 = engine.apply_move(s3, "human", {"card_id": "stowaway", "mode": "insane", "target": "cpu-1"})
        kinds3 = [e["event"] for e in r3["events"]]
        self.assertIn("steal", kinds3)
        self.assertIn("eggs_given", kinds3)


class _InMemoryHTTPResult:
    def __init__(self) -> None:
        self.status = 0
        self.body = io.BytesIO()


def _invoke_handler(
    registry: GameRegistry, method: str, path: str, payload: dict | None = None, token: str | None = None
) -> tuple[int, dict]:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else b""
    res = _InMemoryHTTPResult()

    class _DummyServer:
        pass

    srv = _DummyServer()
    srv.registry = registry  # type: ignore[attr-defined]

    handler = object.__new__(GameHTTPHandler)
    handler.server = srv  # type: ignore[assignment]
    handler.path = path
    handler.headers = {"Content-Length": str(len(raw))}  # type: ignore[assignment]
    if token:
        handler.headers["X-Seat-Token"] = token
    handler.rfile = io.BytesIO(raw)
    handler.wfile = res.body

    def _send_response(code, _message=None):
        res.status = int(code)

    handler.send_response = _send_response  # type: ignore[method-assign]
    handler.send_header = lambda _k, _v: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]

    if method == "GET":
        handler.do_GET()
    else:
        handler.do_POST()
    return res.status, json.loads(res.body.getvalue().decode("utf-8"))


class _FakeLoop:
    def call_soon_threadsafe(self, fn, *args):
        fn(*args)


class _FakeQueue:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def put_nowait(self, item):
        self.items.append(item)


def _seated_game() -> tuple[GameRegistry, str, GameSession, _FakeQueue]:
    """A registry with one game whose referee queue is captured instead of run.

    Its seats start filled with AI (like a host who pressed "fill with AI"); tests open seats explicitly.
    """
    session = GameSession()
    session.fill_open_seats_with_ai()
    queue = _FakeQueue()
    session.attach_loop(_FakeLoop(), queue)  # type: ignore[arg-type]
    registry = GameRegistry()
    return registry, registry.add_session(session), session, queue


def _start_match(session: GameSession) -> dict:
    """Create a match from the session's seats (in seat order, p1 first), publish it, and return the live state."""
    state = engine.create_match(session.match_config("zh", shuffle_seats=False, random_start=False), seed=42)
    session.set_live_state(state)
    session.publish(state, {"interactive": True}, commit=True)
    return state


class TestHTTPServerEndpoints(unittest.TestCase):
    def test_http_move_validation_rejection_double_submit_and_accept(self) -> None:
        registry, gid, session, queue = _seated_game()
        host = session.host_token
        state = engine.create_match(session.match_config("zh", shuffle_seats=False, random_start=False), seed=42)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["investigators", "the_urchin"]
        state["players"][1]["hand"] = ["the_boxer"]
        session.set_live_state(state)
        session.publish(state, {"interactive": True}, commit=True)
        ver_before = session.get_view("p1")["state_version"]
        base = f"/api/games/{gid}"

        # 0. GET /api/config returns static themes + catalog; GET state omits them
        code_cfg, cfg = _invoke_handler(registry, "GET", "/api/config")
        self.assertEqual(code_cfg, 200)
        self.assertEqual(cfg["default_theme"], "zh")
        self.assertIn("catalog", cfg["themes"]["zh"])

        code, view = _invoke_handler(registry, "GET", f"{base}/state", token=host)
        self.assertEqual(code, 200)
        self.assertEqual(view["state_version"], ver_before)
        self.assertEqual(view["viewer_id"], "p1")
        self.assertEqual(view["me"], {"player_id": "p1", "is_host": True})
        self.assertNotIn("themes", view)
        self.assertTrue(all("token" not in s for s in view["seats"]))

        # 1. Illegal card -> 400, state_version unchanged
        code, body = _invoke_handler(registry, "POST", f"{base}/move", {"card_id": "nonexistent", "mode": "sane"}, host)
        self.assertEqual(code, 400)
        self.assertEqual(session.get_view("p1")["state_version"], ver_before)

        # 2. Invalid guess -> 400
        code, _ = _invoke_handler(
            registry, "POST", f"{base}/move",
            {"card_id": "investigators", "mode": "sane", "target": "p2", "guess": "abc"}, host,
        )
        self.assertEqual(code, 400)

        # 3. No token -> 403; legal move with token -> 200, queued with the token's player id
        code, _ = _invoke_handler(registry, "POST", f"{base}/move", {"card_id": "the_urchin", "mode": "sane"})
        self.assertEqual(code, 403)
        code, body = _invoke_handler(registry, "POST", f"{base}/move", {"card_id": "the_urchin", "mode": "sane"}, host)
        self.assertEqual(code, 200)
        self.assertEqual(queue.items[-1]["type"], "human_move")
        self.assertEqual(queue.items[-1]["player_id"], "p1")

        # 4. Double submit while pending -> 400
        code, _ = _invoke_handler(registry, "POST", f"{base}/move", {"card_id": "the_urchin", "mode": "sane"}, host)
        self.assertEqual(code, 400)

        # 5. Control events are routed to the game's queue
        code, _ = _invoke_handler(registry, "POST", f"{base}/next-round", {}, host)
        self.assertEqual(code, 200)
        self.assertEqual(queue.items[-1]["type"], "next_round")

    def test_unknown_game_and_routes_return_404(self) -> None:
        registry = GameRegistry()
        gid = registry.add_session(GameSession())

        code, body = _invoke_handler(registry, "GET", "/api/games/nope/state")
        self.assertEqual(code, 404)
        self.assertEqual(body["code"], "game_not_found")
        code, body = _invoke_handler(registry, "POST", "/api/games/nope/move", {"card_id": "x"})
        self.assertEqual(code, 404)
        self.assertEqual(body["code"], "game_not_found")

        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/bogus", {})
        self.assertEqual(code, 404)
        code, _ = _invoke_handler(registry, "GET", "/api/state")
        self.assertEqual(code, 404)
        code, _ = _invoke_handler(registry, "GET", "/api/games/../state")
        self.assertEqual(code, 404)


class TestDefaultSeats(unittest.TestCase):
    def test_new_game_opens_every_seat_but_the_hosts(self) -> None:
        session = GameSession()
        self.assertEqual([s["kind"] for s in session.public_seats()], ["human", "open", "open", "open"])
        registry = GameRegistry()
        gid = registry.add_session(session)
        _, view = _invoke_handler(registry, "GET", f"/api/games/{gid}/state")
        self.assertTrue(view["joinable"], "friends can join straight away")
        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/new-game", {}, session.host_token)
        self.assertEqual(code, 409, "can't start with open seats")

    def test_host_fills_the_remaining_seats_with_ai(self) -> None:
        registry, gid, session, queue = _seated_game()
        session.publish_lobby()
        for i in (1, 2, 3):
            session.configure_seat(i, "open")
        _, friend = _invoke_handler(registry, "POST", f"/api/games/{gid}/join", {"name": "小李"})

        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/fill-ai", {}, friend["token"])
        self.assertEqual(code, 403, "friends can't fill seats")
        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/fill-ai", {}, session.host_token)
        self.assertEqual(code, 200)
        self.assertEqual(
            [(s["kind"], s["name"]) for s in session.public_seats()],
            [("human", "老王"), ("human", "小李"), ("ai", "李哥"), ("ai", "赵总")],
            "the friend keeps their seat; only open seats get an AI",
        )
        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/new-game", {}, session.host_token)
        self.assertEqual(code, 200)
        code, _ = _invoke_handler(registry, "POST", f"/api/games/{gid}/fill-ai", {}, session.host_token)
        self.assertEqual(code, 409, "seats are locked once the start is accepted")


class TestSeatsAndJoining(unittest.TestCase):
    def test_join_fills_open_seats_in_order_then_refuses(self) -> None:
        registry, gid, session, _q = _seated_game()
        base = f"/api/games/{gid}"
        host = session.host_token
        for idx in (1, 3):
            code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"index": idx, "kind": "open"}, host)
            self.assertEqual(code, 200)

        code, a = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小李"})
        self.assertEqual((code, a["player_id"]), (200, "p2"))
        code, b = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小张"})
        self.assertEqual((code, b["player_id"]), (200, "p4"))
        code, body = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小赵"})
        self.assertEqual((code, body["code"]), (409, "seat_conflict"))

        code, view = _invoke_handler(registry, "GET", f"{base}/state", token=a["token"])
        self.assertEqual(view["me"], {"player_id": "p2", "is_host": False})
        self.assertEqual([s["name"] for s in view["seats"]][1], "小李")
        self.assertEqual(len({session.host_token, a["token"], b["token"]}), 3)

    def test_only_the_host_controls_the_table(self) -> None:
        registry, gid, session, queue = _seated_game()
        base = f"/api/games/{gid}"
        session.configure_seat(1, "open")
        _, guest = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小李"})
        for action, payload in (
            ("seats", {"index": 2, "kind": "open"}),
            ("new-game", {}),
            ("next-round", {}),
            ("lobby", {}),
        ):
            code, body = _invoke_handler(registry, "POST", f"{base}/{action}", payload, guest["token"])
            self.assertEqual(code, 403, action)
            code, _ = _invoke_handler(registry, "POST", f"{base}/{action}", payload, "forged-token")
            self.assertEqual(code, 403, action)
        self.assertEqual(queue.items, [])

        code, _ = _invoke_handler(registry, "POST", f"{base}/new-game", {"theme": "zh"}, session.host_token)
        self.assertEqual(code, 200)
        cfg = queue.items[-1]["payload"]
        self.assertEqual([(s["id"], s["is_human"]) for s in cfg["seats"]],
                         [("p1", True), ("p2", True), ("p3", False), ("p4", False)])

    def test_new_game_randomizes_seats_and_starter_by_default_and_host_can_opt_out(self) -> None:
        registry, gid, session, queue = _seated_game()
        base = f"/api/games/{gid}"
        code, _ = _invoke_handler(registry, "POST", f"{base}/new-game", {}, session.host_token)
        self.assertEqual(code, 200)
        cfg = queue.items[-1]["payload"]
        self.assertTrue(cfg["shuffle_seats"])
        self.assertTrue(cfg["random_start"])

        session.publish_lobby("zh")
        code, _ = _invoke_handler(registry, "POST", f"{base}/new-game",
                                  {"shuffle_seats": False, "random_start": False}, session.host_token)
        self.assertEqual(code, 200)
        cfg = queue.items[-1]["payload"]
        self.assertFalse(cfg["shuffle_seats"])
        self.assertFalse(cfg["random_start"])
        state = engine.create_match(cfg, seed=7)
        self.assertEqual([p["id"] for p in state["players"]], ["p1", "p2", "p3", "p4"])
        self.assertEqual(state["current_player_idx"], 0)

    def test_cannot_start_with_an_open_seat_or_change_seats_mid_match(self) -> None:
        registry, gid, session, queue = _seated_game()
        base = f"/api/games/{gid}"
        host = session.host_token
        session.configure_seat(2, "open")
        code, body = _invoke_handler(registry, "POST", f"{base}/new-game", {}, host)
        self.assertEqual(code, 409)
        self.assertIn("3", body["error"])
        self.assertEqual(queue.items, [])

        session.configure_seat(2, "ai")
        _start_match(session)
        code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"index": 1, "kind": "open"}, host)
        self.assertEqual(code, 409)
        code, _ = _invoke_handler(registry, "POST", f"{base}/join", {"name": "late"})
        self.assertEqual(code, 409)

    def test_unseated_callers_get_only_a_join_view(self) -> None:
        registry, gid, session, _q = _seated_game()
        base = f"/api/games/{gid}"
        code, view = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertEqual((code, view["phase"], view["joinable"]), (200, "join", False))
        session.configure_seat(1, "open")
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token="forged-token")
        self.assertTrue(view["joinable"])

        session.configure_seat(1, "ai")
        _start_match(session)
        _, view = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertEqual(view["phase"], "join")
        self.assertTrue(view["match_running"])
        for leaked in ("players", "your_hand", "legal_moves", "public_log", "presentation"):
            self.assertNotIn(leaked, view)

    def test_each_seat_sees_only_its_own_hand(self) -> None:
        registry, gid, session, _q = _seated_game()
        base = f"/api/games/{gid}"
        session.configure_seat(1, "open")
        _, guest = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小李"})
        state = _start_match(session)
        for token, pid in ((session.host_token, "p1"), (guest["token"], "p2")):
            _, view = _invoke_handler(registry, "GET", f"{base}/state", token=token)
            self.assertEqual(view["viewer_id"], pid)
            self.assertEqual([c["id"] for c in view["your_hand"]], engine.get_player(state, pid)["hand"])
            self.assertTrue(all("hand" not in p for p in view["players"] if p["id"] != pid))

    def test_seats_lock_once_a_start_is_accepted_until_the_lobby(self) -> None:
        registry, gid, session, queue = _seated_game()
        base = f"/api/games/{gid}"
        host = session.host_token
        session.configure_seat(1, "open")
        _, guest = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小李"})

        # Start accepted, referee hasn't published the match yet (the queue is captured).
        code, _ = _invoke_handler(registry, "POST", f"{base}/new-game", {}, host)
        self.assertEqual(code, 200)
        code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"index": 1, "kind": "ai"}, host)
        self.assertEqual(code, 409, "removing a friend the queued match still expects")
        self.assertEqual(session.player_id_for_token(guest["token"]), "p2")
        code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"index": 2, "kind": "open"}, host)
        self.assertEqual(code, 409)
        code, _ = _invoke_handler(registry, "POST", f"{base}/join", {"name": "late"})
        self.assertEqual(code, 409)

        # Restarting while locked is fine: the seats are unchanged.
        code, _ = _invoke_handler(registry, "POST", f"{base}/new-game", {}, host)
        self.assertEqual(code, 200)
        self.assertEqual(len(queue.items), 2)

        # Back in the lobby, seats are editable again.
        session.publish_lobby()
        code, _ = _invoke_handler(registry, "POST", f"{base}/seats", {"index": 1, "kind": "ai"}, host)
        self.assertEqual(code, 200)

    def test_seated_player_outside_the_running_match_gets_the_join_screen(self) -> None:
        registry, gid, session, _q = _seated_game()
        base = f"/api/games/{gid}"
        _start_match(session)  # p1 human, p2-p4 AI
        session.seats[1].update(kind="human", token="tok-outside")  # simulate a seat the match doesn't know
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token="tok-outside")
        self.assertEqual(view["phase"], "join")
        self.assertTrue(view["match_running"])
        self.assertNotIn("players", view)

    def test_seat_index_must_be_a_real_integer(self) -> None:
        registry, gid, session, _q = _seated_game()
        for bad in (True, False, "1", 1.0, None, 4, -1):
            code, _ = _invoke_handler(
                registry, "POST", f"/api/games/{gid}/seats", {"index": bad, "kind": "open"}, session.host_token
            )
            self.assertEqual(code, 409, repr(bad))
        self.assertEqual([s["kind"] for s in session.public_seats()], ["human", "ai", "ai", "ai"])

    def test_fallback_names_come_from_the_theme(self) -> None:
        import themes

        session = GameSession()
        session.fill_open_seats_with_ai()
        session.configure_seat(3, "open")
        _token, pid = session.join("   ")
        self.assertEqual(pid, "p4")
        self.assertEqual(session.public_seats()[3]["name"], themes.t("zh", "default_player_name", n=4))

    def test_removing_a_friend_revokes_their_token(self) -> None:
        registry, gid, session, _q = _seated_game()
        base = f"/api/games/{gid}"
        session.configure_seat(1, "open")
        _, guest = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小李"})
        session.configure_seat(1, "ai")
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token=guest["token"])
        self.assertEqual(view["phase"], "join")
        self.assertEqual(session.public_seats()[1]["name"], "张阿姨")


class TestPresenceAndReissue(unittest.TestCase):
    def _two_humans_mid_match(self):
        registry, gid, session, queue = _seated_game()
        now = [1000.0]
        session.clock = lambda: now[0]
        session.configure_seat(1, "open")
        _, guest = _invoke_handler(registry, "POST", f"/api/games/{gid}/join", {"name": "小李"})
        state = _start_match(session)
        return registry, gid, session, queue, guest["token"], state, now

    def test_seat_goes_offline_when_its_browser_stops_polling(self) -> None:
        registry, gid, session, _q, guest, _state, now = self._two_humans_mid_match()
        base = f"/api/games/{gid}"
        _invoke_handler(registry, "GET", f"{base}/state", token=guest)
        now[0] += 5
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token=session.host_token)
        self.assertTrue(view["seats"][1]["online"])
        self.assertTrue(view["seats"][2]["online"], "AI seats are always online")
        now[0] += 6  # 11 s since the friend's last poll
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token=session.host_token)
        self.assertFalse(view["seats"][1]["online"])
        self.assertTrue(view["seats"][0]["online"], "the host's own polling keeps the host online")
        _invoke_handler(registry, "GET", f"{base}/state", token=guest)
        self.assertTrue(session.public_seats()[1]["online"])

    def test_host_reissues_a_seat_mid_match_and_a_new_browser_takes_it_over(self) -> None:
        registry, gid, session, _q, guest, state, _now = self._two_humans_mid_match()
        base = f"/api/games/{gid}"
        hand = list(engine.get_player(state, "p2")["hand"])

        code, _ = _invoke_handler(registry, "POST", f"{base}/reissue", {"index": 1}, guest)
        self.assertEqual(code, 403, "friends can't reissue seats")
        for bad in (0, 2, True, "1"):
            code, _ = _invoke_handler(registry, "POST", f"{base}/reissue", {"index": bad}, session.host_token)
            self.assertEqual(code, 409, repr(bad))

        code, _ = _invoke_handler(registry, "POST", f"{base}/reissue", {"index": 1}, session.host_token)
        self.assertEqual(code, 200)
        _, old = _invoke_handler(registry, "GET", f"{base}/state", token=guest)
        self.assertEqual(old["phase"], "join", "the old token stops working")

        _, visitor = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertTrue(visitor["joinable"])
        self.assertEqual(visitor["reclaim_name"], "小李")
        self.assertNotIn("players", visitor)

        code, taken = _invoke_handler(registry, "POST", f"{base}/join", {"name": "someone else"})
        self.assertEqual((code, taken["player_id"]), (200, "p2"))
        _, view = _invoke_handler(registry, "GET", f"{base}/state", token=taken["token"])
        self.assertEqual(view["viewer_id"], "p2")
        self.assertEqual([c["id"] for c in view["your_hand"]], hand)
        self.assertEqual(session.public_seats()[1]["name"], "小李", "the seat keeps its name")

        code, _ = _invoke_handler(registry, "POST", f"{base}/join", {"name": "late"})
        self.assertEqual(code, 409, "nothing left to take mid-match")

    def test_join_screens_see_a_seat_reopen_and_get_taken_mid_match(self) -> None:
        registry, gid, session, _q, guest, _state, _now = self._two_humans_mid_match()
        base = f"/api/games/{gid}"
        _, host_before = _invoke_handler(registry, "GET", f"{base}/state", token=session.host_token)
        _, visitor = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertFalse(visitor["joinable"])

        _invoke_handler(registry, "POST", f"{base}/reissue", {"index": 1}, session.host_token)
        _, reopened = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertGreater(reopened["state_version"], visitor["state_version"], "visitor must re-render")
        self.assertTrue(reopened["joinable"])

        _invoke_handler(registry, "POST", f"{base}/join", {"name": "x"})
        _, taken = _invoke_handler(registry, "GET", f"{base}/state")
        self.assertGreater(taken["state_version"], reopened["state_version"], "others see it was taken")
        self.assertFalse(taken["joinable"])

        _, host_after = _invoke_handler(registry, "GET", f"{base}/state", token=session.host_token)
        self.assertEqual(host_after["state_version"], host_before["state_version"],
                         "seated players' views (and animations) are untouched")

    def test_unclaimed_reopened_seat_becomes_open_in_the_lobby(self) -> None:
        registry, gid, session, _q, _guest, _state, _now = self._two_humans_mid_match()
        base = f"/api/games/{gid}"
        _invoke_handler(registry, "POST", f"{base}/reissue", {"index": 1}, session.host_token)
        session.publish_lobby()
        seat = session.public_seats()[1]
        self.assertEqual((seat["kind"], seat["reclaimable"], seat["name"]), ("open", False, ""))
        code, body = _invoke_handler(registry, "POST", f"{base}/new-game", {}, session.host_token)
        self.assertEqual(code, 409)
        self.assertIn("2", body["error"])
        code, joined = _invoke_handler(registry, "POST", f"{base}/join", {"name": "小王"})
        self.assertEqual((code, joined["player_id"]), (200, "p2"))
        self.assertEqual(session.public_seats()[1]["name"], "小王")

    def test_config_reports_the_public_url(self) -> None:
        registry = GameRegistry()
        _code, cfg = _invoke_handler(registry, "GET", "/api/config")
        self.assertIsNone(cfg["public_url"])
        from server import get_config

        self.assertEqual(get_config("https://x.example")["public_url"], "https://x.example")


if __name__ == "__main__":
    unittest.main()
