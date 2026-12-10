#!/usr/bin/env python3
"""
Drop-in PyTorch neural-network agent factory for RefereeController.

Runs inference on CPU (<1ms per move, zero API calls), supports Easy / Medium / Hard
checkpoints + optional temperature scaling, and works directly with referee_runner.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import engine
from rl.encoding import (
    action_idx_to_move,
    choose_tillinghast_redistribution,
    encode_observation,
    legal_action_mask,
)
from rl.model import PolicyValueMLP

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

DIFFICULTY_DEFAULTS: dict[str, tuple[str, float, bool]] = {
    "nn_easy": ("ppo_easy.pt", 1.4, False),
    "nn_medium": ("ppo_medium.pt", 0.9, False),
    "nn_hard": ("ppo_hard.pt", 0.4, True),
}


def make_nn_agent_factory(
    *,
    models_dir: Path = MODELS_DIR,
    state_path: Path = engine.GAME_STATE_PATH,
    default_checkpoint: str = "ppo_hard.pt",
    temperature: float | None = None,
    greedy: bool | None = None,
):
    """Return an AgentFactory compatible with RefereeController (runs strictly on CPU)."""
    loaded_cache: dict[str, PolicyValueMLP] = {}

    def _get_model(ckpt_name: str) -> PolicyValueMLP:
        if ckpt_name not in loaded_cache:
            ckpt_path = models_dir / ckpt_name
            if not ckpt_path.exists():
                ckpt_path = models_dir / default_checkpoint
            loaded_cache[ckpt_name] = PolicyValueMLP.load(ckpt_path, device="cpu")
        return loaded_cache[ckpt_name]

    def factory(_player_id: str, model_key: str):
        ckpt_name, def_temp, def_greedy = DIFFICULTY_DEFAULTS.get(
            model_key, (default_checkpoint, 0.7, False)
        )
        eff_temp = temperature if temperature is not None else def_temp
        eff_greedy = greedy if greedy is not None else def_greedy
        net = _get_model(ckpt_name)

        async def call_turn(view: dict[str, Any]) -> dict[str, Any]:
            player_id = view["you"]
            state = engine.read_game_state(state_path)
            if state["phase"] == "awaiting_tillinghast_redistribute":
                return choose_tillinghast_redistribution(state, player_id)
            obs = encode_observation(state, player_id)
            mask = legal_action_mask(state, player_id)
            act_idx, _, _ = net.act(obs, mask, device="cpu", temperature=eff_temp, greedy=eff_greedy)
            return action_idx_to_move(state, player_id, act_idx)

        return call_turn

    return factory
