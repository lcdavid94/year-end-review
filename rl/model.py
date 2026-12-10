#!/usr/bin/env python3
"""
PyTorch Actor-Critic MLP for 《年终述职》 (Year-End Review 27-card game).

Compact (~160K parameters, ~650 KB on disk, <1ms CPU inference) with strict
legal-action masking before softmax so illegal moves have zero probability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl.encoding import NUM_ACTIONS, OBS_DIM


class PolicyValueMLP(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        logits = self.policy_head(h)
        if temperature != 1.0:
            logits = logits / max(1e-3, temperature)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(
        self,
        obs: list[float],
        mask: list[bool],
        *,
        device: torch.device | str = "cpu",
        temperature: float = 1.0,
        greedy: bool = False,
    ) -> tuple[int, float, float]:
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)
        logits, value = self.forward(obs_t, mask_t, temperature=temperature)
        dist = Categorical(logits=logits)
        if greedy:
            action = int(torch.argmax(logits, dim=-1).item())
            log_prob = float(dist.log_prob(torch.tensor([action], device=device)).item())
        else:
            action_t = dist.sample()
            action = int(action_t.item())
            log_prob = float(dist.log_prob(action_t).item())
        return action, log_prob, float(value.item())

    def save(self, path: Path | str, meta: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "hidden_dim": self.hidden_dim,
            "state_dict": self.state_dict(),
            "meta": meta or {},
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: Path | str, device: torch.device | str = "cpu") -> "PolicyValueMLP":
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        model = cls(
            obs_dim=int(ckpt["obs_dim"]),
            num_actions=int(ckpt["num_actions"]),
            hidden_dim=int(ckpt["hidden_dim"]),
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()
        return model
