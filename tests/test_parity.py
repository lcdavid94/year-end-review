import os
import unittest

import engine
from game_session import GameSession
import referee_runner as rr

# 5 seeds by default keeps the suite fast; set PARITY_SEEDS=20 (or more) for the full sweep before refactors.
PARITY_SEEDS = max(1, int(os.environ.get("PARITY_SEEDS", "5")))


def _run(coro):
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _game_snapshot(state: dict) -> dict:
    """Extract only rule-authoritative game fields (excluding cosmetic banners/presentation/timestamps)."""
    rr_res = state.get("round_result")
    return {
        "round": state["round"],
        "phase": state["phase"],
        "current_player_idx": state["current_player_idx"],
        "deck": list(state["deck"]),
        "set_aside_card": state["set_aside_card"],
        "stowaway_eggs_available": state["stowaway_eggs_available"],
        "deck_face_up": state["deck_face_up"],
        "rlyeh_owner": state["rlyeh_owner"],
        "round_winners": sorted(rr_res["winner_ids"]) if rr_res else None,
        "match_winner": sorted((state.get("match_winner") or {}).get("ids") or []),
        "players": [
            {
                "id": p["id"],
                "hand": list(p["hand"]),
                "discards": list(p["discards"]),
                "sane_tokens": p["sane_tokens"],
                "insane_tokens": p["insane_tokens"],
                "active": p["active"],
                "protected": p["protected"],
                "elimination_immune": p["elimination_immune"],
            }
            for p in state["players"]
        ],
        "log_sig": [(e["kind"], e["actor"]) for e in state["public_log"]],
    }


class TestRefereeEngineParity(unittest.TestCase):
    def test_seeded_matches_produce_identical_state_through_referee_and_engine(self) -> None:
        def det_factory(_pid: str, _model: str):
            async def call_turn(state: dict, pid: str) -> dict:
                return rr.build_fallback_move(state, pid)

            return call_turn

        for seed in range(1, PARITY_SEEDS + 1):
            # --- Engine-only path ---
            eng_state = engine.create_match({"human_name": "老王", "cpus": engine.DEFAULT_CPUS}, seed=seed)
            engine.advance_until_input(eng_state)

            # --- Referee path (pace_scale=0.0) ---
            session = GameSession()
            ctrl = rr.RefereeController(
                agent_factory=det_factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
            _run(
                ctrl.handle_event(
                    {"type": "new_game", "payload": {"human_name": "老王", "cpus": engine.DEFAULT_CPUS}},
                    seed=seed,
                )
            )

            # Step both paths to completion, comparing after every human decision point / round end
            guard = 0
            while eng_state["phase"] != "match_over" and guard < 200:
                guard += 1
                # Drive engine-only CPUs until human input or round/match end
                while eng_state["phase"] in (
                    "awaiting_move",
                    "awaiting_rlyeh_decision",
                    "awaiting_tillinghast_redistribute",
                ):
                    cur_id = eng_state["players"][eng_state["current_player_idx"]]["id"]
                    if cur_id == "human":
                        break
                    mv = rr.build_fallback_move(eng_state, cur_id)
                    res = engine.apply_move(eng_state, cur_id, mv)
                    self.assertTrue(res["ok"], f"seed={seed} engine CPU move failed: {res}")
                    if eng_state["phase"] == "turn_start":
                        engine.advance_until_input(eng_state)

                assert ctrl.state is not None
                self.assertEqual(
                    _game_snapshot(ctrl.state),
                    _game_snapshot(eng_state),
                    f"Divergence at seed={seed}, step={guard}",
                )

                if eng_state["phase"] == "match_over":
                    break

                if eng_state["phase"] == "round_over":
                    engine.start_new_round(eng_state)
                    engine.advance_until_input(eng_state)
                    _run(ctrl.handle_event({"type": "next_round", "payload": {}}))
                else:
                    # Human's turn
                    hm = rr.build_fallback_move(eng_state, "human")
                    res = engine.apply_move(eng_state, "human", hm)
                    self.assertTrue(res["ok"], f"seed={seed} engine human move failed: {res}")
                    if eng_state["phase"] == "turn_start":
                        engine.advance_until_input(eng_state)
                    _run(ctrl.handle_event({"type": "human_move", "player_id": "human", "payload": hm}))

            assert ctrl.state is not None
            self.assertEqual(eng_state["phase"], "match_over", f"seed={seed} did not finish")
            self.assertEqual(_game_snapshot(ctrl.state), _game_snapshot(eng_state), f"Final divergence at seed={seed}")


if __name__ == "__main__":
    unittest.main()
