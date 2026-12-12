#!/usr/bin/env python3
"""
Drop-in PyTorch neural-network agent factory for RefereeController.

Runs inference on CPU (<1ms per move, zero API calls), supports Easy / Medium / Hard
checkpoints + optional temperature scaling, and reads directly from the in-memory state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rl.encoding import (
    Layout,
    action_idx_to_move,
    choose_tillinghast_redistribution,
    encode_observation,
    layout_for_dims,
    legal_action_mask,
)
from rl.rule_policy import is_self_defeating
from rl.model import PolicyValueMLP

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Difficulties whose moves skip self-defeating plays (see block_self_defeating). Off for now: turn it on for a
# level if evaluation shows its randomness makes it knock itself out noticeably often.
BLOCK_SELF_DEFEATING: dict[str, bool] = {"nn_easy": False, "nn_medium": False, "nn_hard": False}


def block_self_defeating(state: dict[str, Any], player_id: str, mask: list[bool], layout: Layout) -> list[bool]:
    """Remove moves that knock the player out (rule_policy.is_self_defeating) from `mask`, unless every legal
    move is one of them. Play-time only: training keeps them, so the model learns why they're bad."""
    legal = [i for i, ok in enumerate(mask) if ok]
    safe = [i for i in legal if not is_self_defeating(state, player_id, action_idx_to_move(state, player_id, i, layout))]
    if not safe or len(safe) == len(legal):
        return mask
    keep = set(safe)
    return [i in keep for i in range(len(mask))]


DIFFICULTY_DEFAULTS: dict[str, tuple[str, float, bool]] = {
    "nn_easy": ("ppo_easy.pt", 1.4, False),
    "nn_medium": ("ppo_medium.pt", 0.9, False),
    "nn_hard": ("ppo_hard.pt", 0.4, True),
}


def make_nn_agent_factory(
    *,
    models_dir: Path = MODELS_DIR,
    default_checkpoint: str = "ppo_hard.pt",
    temperature: float | None = None,
    greedy: bool | None = None,
    block_self_defeating_moves: bool | None = None,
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
        eff_block = (
            block_self_defeating_moves
            if block_self_defeating_moves is not None
            else BLOCK_SELF_DEFEATING.get(model_key, False)
        )
        net = _get_model(ckpt_name)
        # Older checkpoints use the original 4-seat layout; newer ones the 3-6 seat layout.
        layout = layout_for_dims(net.obs_dim, net.num_actions)

        async def call_turn(state: dict[str, Any], player_id: str) -> dict[str, Any]:
            if state["phase"] == "awaiting_tillinghast_redistribute":
                return choose_tillinghast_redistribution(state, player_id)
            obs = encode_observation(state, player_id, layout)
            mask = legal_action_mask(state, player_id, layout)
            if eff_block:
                mask = block_self_defeating(state, player_id, mask, layout)
            act_idx, _, _ = net.act(obs, mask, device="cpu", temperature=eff_temp, greedy=eff_greedy)
            return action_idx_to_move(state, player_id, act_idx, layout)

        return call_turn

    return factory
