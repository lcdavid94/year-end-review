import copy
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest

import engine
from rl.encoding import (
    NUM_ACTIONS,
    OBS_DIM,
    action_idx_to_move,
    choose_tillinghast_redistribution,
    encode_observation,
    legal_action_mask,
)
from rl import rule_policy
from rl.env import YearEndReviewEnv, heuristic_policy, random_legal_policy

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestRLEncodingAndEnv(unittest.TestCase):
    def test_observation_is_strictly_leak_proof(self) -> None:
        state1 = engine.create_match({"theme": "zh"}, seed=42)
        engine.advance_until_input(state1)

        # Mutate all opponents' hidden hands while keeping human's hand and public state identical
        state2 = copy.deepcopy(state1)
        state2["players"][1]["hand"] = ["cthulhu"]
        state2["players"][2]["hand"] = ["shoggoth"]
        state2["players"][3]["hand"] = ["the_dilettante"]

        obs1 = encode_observation(state1, "human")
        obs2 = encode_observation(state2, "human")
        self.assertEqual(len(obs1), OBS_DIM)
        self.assertEqual(obs1, obs2)

    def test_legal_action_mask_matches_engine_across_full_random_matches(self) -> None:
        rng = random.Random(123)
        env = YearEndReviewEnv(seed=123)
        for m in range(5):
            env.reset(seed=1000 + m)
            done = False
            steps = 0
            while not done and steps < 300:
                steps += 1
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                self.assertEqual(len(obs), OBS_DIM)
                self.assertEqual(len(mask), NUM_ACTIONS)
                legal_indices = [i for i, ok in enumerate(mask) if ok]
                self.assertGreater(len(legal_indices), 0)
                act = random_legal_policy(obs, mask, env.state, pid, rng=rng)
                done, _ = env.step(act)
            self.assertTrue(done)
            self.assertEqual(env.state["phase"], "match_over")

    def test_heuristic_beats_random_over_matches(self) -> None:
        rng = random.Random(77)
        env = YearEndReviewEnv(seed=77)
        wins = 0
        total = 40
        for i in range(total):
            env.reset(seed=5000 + i)
            done = False
            while not done:
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                if pid == "human":
                    act = heuristic_policy(obs, mask, env.state, pid, rng=rng)
                else:
                    act = random_legal_policy(obs, mask, env.state, pid, rng=rng)
                done, _ = env.step(act)
            winners = (env.state.get("match_winner") or {}).get("ids") or []
            if "human" in winners:
                wins += 1
        # 4-player random baseline is 25%; heuristic should clearly beat it
        self.assertGreater(wins / total, 0.35)

    def test_heuristic_policy_plays_exactly_the_rule_policy_move(self) -> None:
        """heuristic_policy is rl.rule_policy converted to action indices: every move it picks must be
        legal and convert back to the very move the rule policy chose."""
        env = YearEndReviewEnv(seed=11)
        checked = 0
        for i in range(12):
            env.reset(seed=900 + i)
            done = False
            while not done:
                pid = env.current_player_id()
                obs, mask = env.observe(pid)
                move = rule_policy.choose_move(env.state, pid, random.Random(checked))
                act = heuristic_policy(obs, mask, env.state, pid, rng=random.Random(checked))
                self.assertTrue(mask[act])
                if sum(mask) > 1:
                    self.assertEqual(rule_policy.move_to_action_idx(env.state, pid, move), act)
                    self.assertEqual(action_idx_to_move(env.state, pid, act), move)
                    checked += 1
                done, _ = env.step(act)
        self.assertGreater(checked, 100)

    def test_tillinghast_helper_produces_valid_assignment(self) -> None:
        state = engine.create_match({"theme": "zh"}, seed=9)
        state["players"][0]["discards"] = ["cultists"]
        state["players"][0]["hand"] = ["randall_tillinghast", "stowaway_eggs"]
        state["players"][1]["hand"] = ["the_dilettante"]
        state["players"][2]["hand"] = ["investigators"]
        state["players"][3]["hand"] = ["the_musician"]
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"

        res = engine.apply_move(state, "human", {"card_id": "randall_tillinghast", "mode": "insane"})
        self.assertTrue(res["ok"])
        self.assertEqual(state["phase"], "awaiting_tillinghast_redistribute")

        mv = choose_tillinghast_redistribution(state, "human")
        res2 = engine.apply_move(state, "human", mv)
        self.assertTrue(res2["ok"], f"Tillinghast helper move rejected: {res2}")
        # Should keep the_dilettante (8) and give stowaway_eggs away!
        self.assertEqual(state["players"][0]["hand"], ["the_dilettante"])

    def test_private_notes_match_by_player_id_even_with_prefix_names(self) -> None:
        from rl.encoding import CARD_TO_IDX, NUM_CARDS

        cpus = [
            {"id": "cpu-1", "name": "CPU 1", "model": "nn_easy"},
            {"id": "cpu-2", "name": "CPU 10", "model": "nn_easy"},
            {"id": "cpu-3", "name": "CPU 100", "model": "nn_easy"},
        ]
        state = engine.create_match({"human_name": "You", "cpus": cpus}, seed=17)
        state["current_player_idx"] = 0
        state["phase"] = "awaiting_move"
        state["players"][0]["hand"] = ["the_fed", "the_boxer"]
        state["players"][1]["hand"] = ["the_urchin"]
        state["players"][2]["hand"] = ["cthulhu"]
        state["players"][3]["hand"] = ["the_sailor"]

        # Peek at cpu-2 ("CPU 10") holding cthulhu — must NOT bleed into cpu-1 ("CPU 1")!
        res = engine.apply_move(state, "human", {"card_id": "the_fed", "mode": "sane", "target": "cpu-2"})
        self.assertTrue(res["ok"])
        notes = state["players"][0]["private_notes"]
        self.assertEqual(notes[-1]["cards"][0]["player_id"], "cpu-2")

        obs = encode_observation(state, "human")
        priv_block = obs[-3 * NUM_CARDS :]
        opp1_vec = priv_block[0:NUM_CARDS]
        opp2_vec = priv_block[NUM_CARDS : 2 * NUM_CARDS]
        opp3_vec = priv_block[2 * NUM_CARDS : 3 * NUM_CARDS]
        self.assertEqual(sum(opp1_vec), 0.0)
        self.assertEqual(opp2_vec[CARD_TO_IDX["cthulhu"]], 1.0)
        self.assertEqual(sum(opp3_vec), 0.0)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestPyTorchMLPAndPPO(unittest.TestCase):
    def test_model_forward_save_load_and_mini_ppo_step(self) -> None:
        import torch
        from rl.model import PolicyValueMLP
        from rl.train_ppo import collect_rollout, ppo_update

        model = PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=64)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        batch = collect_rollout(
            model,
            [],
            min_steps=64,
            gamma=0.99,
            gae_lambda=0.95,
            rng=random.Random(1),
            infer_device=torch.device("cpu"),
        )
        metrics = ppo_update(model, opt, batch, train_device=torch.device("cpu"), epochs=1, minibatch_size=32)
        self.assertIn("pi_loss", metrics)
        self.assertIn("vf_loss", metrics)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "test_model.pt"
            model.save(ckpt, {"test": True})
            loaded = PolicyValueMLP.load(ckpt, device="cpu")
            env = YearEndReviewEnv(seed=5)
            env.reset(seed=5)
            obs, mask = env.observe()
            act, _, _ = loaded.act(obs, mask, device="cpu", greedy=True)
            self.assertTrue(mask[act])
            mv = action_idx_to_move(env.state, env.current_player_id(), act)
            self.assertIsInstance(mv, dict)

    def test_nn_agent_factory_drives_referee_controller(self) -> None:
        from game_session import GameSession
        from referee_runner import RefereeController
        from rl.model import PolicyValueMLP
        from rl.nn_agent import make_nn_agent_factory

        def _run(coro):
            try:
                while True:
                    coro.send(None)
            except StopIteration as stop:
                return stop.value

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=64).save(models_dir / "ppo_hard.pt")

            session = GameSession()
            factory = make_nn_agent_factory(models_dir=models_dir)
            ctrl = RefereeController(
                agent_factory=factory,
                session=session,
                log_fn=lambda _m: None,
                cpu_timeout_s=None,
                pace_scale=0.0,
            )
            cpus = [
                {"id": "cpu-1", "name": "张阿姨", "model": "nn_hard"},
                {"id": "cpu-2", "name": "李哥", "model": "nn_medium"},
                {"id": "cpu-3", "name": "赵总", "model": "nn_easy"},
            ]
            resp = _run(
                ctrl.handle_event(
                    {"type": "new_game", "payload": {"human_name": "老王", "cpus": cpus}},
                    seed=21,
                )
            )
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["awaiting"], "human")
            self.assertEqual(session.committed_state, ctrl.state)

    def test_saved_checkpoints_load_with_weights_only_true(self) -> None:
        from rl.model import PolicyValueMLP
        from rl.nn_agent import MODELS_DIR

        for name in ("ppo_easy.pt", "ppo_medium.pt", "ppo_hard.pt"):
            ckpt = MODELS_DIR / name
            if not ckpt.exists():
                self.skipTest(f"{ckpt} not present")
            model = PolicyValueMLP.load(ckpt, device="cpu")
            self.assertEqual(model.obs_dim, OBS_DIM)
            self.assertEqual(model.num_actions, NUM_ACTIONS)


if __name__ == "__main__":
    unittest.main()
