#!/usr/bin/env python3
"""
Drop-in PyTorch neural-network agent factory for RefereeController.

Runs inference on CPU (<1ms per move, zero API calls) and reads directly from the in-memory state.

All three difficulties use the same trained model (models/ppo.pt); they differ only in how much randomness is
added to its choices (PlayStyle): hard always plays the model's top move, medium and easy sample more loosely
and sometimes play a random legal move. The settings are calibrated per table size against rule bots with
rl/calibrate_difficulty.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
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
MODEL_FILE = "ppo.pt"

def block_self_defeating(state: dict[str, Any], player_id: str, mask: list[bool], layout: Layout) -> list[bool]:
    """Remove moves that knock the player out (rule_policy.is_self_defeating) from `mask`, unless every legal
    move is one of them. Play-time only: training keeps them, so the model learns why they're bad."""
    legal = [i for i, ok in enumerate(mask) if ok]
    safe = [i for i in legal if not is_self_defeating(state, player_id, action_idx_to_move(state, player_id, i, layout))]
    if not safe or len(safe) == len(legal):
        return mask
    keep = set(safe)
    return [i in keep for i in range(len(mask))]


@dataclass(frozen=True)
class PlayStyle:
    """How a difficulty turns the model's move preferences into a move.

    greedy: always the model's top move (temperature is then unused).
    temperature: >1 flattens the preferences (weaker), <1 sharpens them.
    random_move_share: chance of ignoring the model and playing a uniformly random legal move.
    block_self_defeating: never pick a move that knocks the player out when a safe one exists (see
        block_self_defeating), so the randomness makes it weaker without looking silly.
    """

    temperature: float = 1.0
    greedy: bool = False
    random_move_share: float = 0.0
    block_self_defeating: bool = False


# Calibrated with rl/calibrate_difficulty.py against rule bots, as win share / fair share averaged over 3-6
# players (1.00 = an average seat). Targets: hard as strong as the model gets (~1.2), medium a bit below an
# average seat (~0.9), easy clearly weaker (~0.6). Temperature barely changes strength (the model is confident),
# so the random-move share sets the level; the self-knockout block keeps that randomness from looking silly.
# Each level measured within luck of the same strength at every table size, so there is no per-size table.
DIFFICULTY_DEFAULTS: dict[str, PlayStyle] = {
    "nn_easy": PlayStyle(random_move_share=0.9, block_self_defeating=True),
    "nn_medium": PlayStyle(random_move_share=0.35, block_self_defeating=True),
    "nn_hard": PlayStyle(greedy=True),
}
DEFAULT_STYLE = DIFFICULTY_DEFAULTS["nn_medium"]


def choose_action(
    net: PolicyValueMLP,
    layout: Layout,
    state: dict[str, Any],
    player_id: str,
    style: PlayStyle,
    rng: random.Random,
) -> dict[str, Any]:
    """The engine move `net` plays for `player_id` under `style`."""
    mask = legal_action_mask(state, player_id, layout)
    if style.block_self_defeating:
        mask = block_self_defeating(state, player_id, mask, layout)
    if style.random_move_share > 0 and rng.random() < style.random_move_share:
        act_idx = rng.choice([i for i, ok in enumerate(mask) if ok])
    else:
        obs = encode_observation(state, player_id, layout)
        act_idx, _, _ = net.act(obs, mask, device="cpu", temperature=style.temperature, greedy=style.greedy)
    return action_idx_to_move(state, player_id, act_idx, layout)


def make_nn_agent_factory(
    *,
    models_dir: Path = MODELS_DIR,
    checkpoint: str = MODEL_FILE,
    default_style: PlayStyle = DEFAULT_STYLE,
    style: PlayStyle | None = None,
    seed: int | None = None,
):
    """Return an AgentFactory compatible with RefereeController (runs strictly on CPU).

    Seats pick their difficulty by model key (nn_easy / nn_medium / nn_hard); an unknown key plays with
    default_style. `style` overrides every difficulty (for testing).
    """
    net: PolicyValueMLP | None = None
    rng = random.Random(seed)

    def _get_model() -> PolicyValueMLP:
        nonlocal net
        if net is None:
            net = PolicyValueMLP.load(models_dir / checkpoint, device="cpu")
        return net

    def factory(_player_id: str, model_key: str):
        eff_style = style or DIFFICULTY_DEFAULTS.get(model_key, default_style)
        model = _get_model()
        # Older checkpoints use the original 4-seat layout; newer ones the 3-6 seat layout.
        layout = layout_for_dims(model.obs_dim, model.num_actions)

        async def call_turn(state: dict[str, Any], player_id: str) -> dict[str, Any]:
            if state["phase"] == "awaiting_tillinghast_redistribute":
                return choose_tillinghast_redistribution(state, player_id)
            return choose_action(model, layout, state, player_id, eff_style, rng)

        return call_turn

    return factory
