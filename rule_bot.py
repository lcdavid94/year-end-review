#!/usr/bin/env python3
"""
The game's temporary "rule" AI seat option.

The neural-network bots only understand four seats so far (see rl/encoding.py). Until they're retrained,
the host can pick the rule-based policy (model "rule") for AI seats, e.g. at 5-6 player tables. Nothing
picks it automatically. The policy itself lives in rl/rule_policy.py, where training also uses it; this
file only plugs it into the game, so it can be deleted once the NN bots support every table size.
"""

from __future__ import annotations

import random
from typing import Any, Awaitable, Callable

from rl.rule_policy import choose_move

AgentCallable = Callable[[dict[str, Any], str], Awaitable[dict[str, Any]]]
AgentFactory = Callable[[str, str], AgentCallable]

RULE_MODEL = "rule"


def make_rule_agent(rng: random.Random | None = None) -> AgentCallable:
    async def call_turn(state: dict[str, Any], player_id: str) -> dict[str, Any]:
        return choose_move(state, player_id, rng)

    return call_turn


def with_rule_bot(nn_factory: AgentFactory) -> AgentFactory:
    """Wrap the neural-network agent factory so seats whose model is `rule` get the rule-based policy; every
    other seat goes to the neural network as before."""
    rule_agent = make_rule_agent()

    def factory(player_id: str, model_key: str) -> AgentCallable:
        if model_key == RULE_MODEL:
            return rule_agent
        return nn_factory(player_id, model_key)

    return factory
