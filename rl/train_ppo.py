#!/usr/bin/env python3
"""
Self-Play PPO Trainer for 《年终述职》 (Year-End Review 27-card game).

Features:
- Trains PolicyValueMLP via clipped PPO + GAE + entropy regularization.
- Uses an opponent pool (latest self + past checkpoints + heuristic bot) to prevent cycling.
- Practises every table size (3-6 players by default) with shuffled seating, so one model plays them all.
- Saves the final model as ppo.pt (under models/ unless --save-dir is given); every difficulty plays it.
- Prints live win-rate benchmarks vs. Random-Legal and Heuristic (rule bot) baselines for each table size.

Usage:
    python rl/train_ppo.py --iterations 120 --steps-per-iter 4096
    python rl/train_ppo.py --save-dir runs/try1 --table-sizes 3 4 5 6 --size-weights 1 1 2 2
    python rl/train_ppo.py --save-dir runs/long --iterations 1000 --checkpoint-every 100 --eval-every 25
        (then compare the checkpoints: python rl/compare_checkpoints.py runs/long)
    (runs/ is git-ignored, so trial runs never touch models/ or show up as changes)
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl import rule_policy
from rl.encoding import (
    CURRENT,
    NUM_ACTIONS,
    OBS_DIM,
    TABLE_SIZES,
    action_idx_to_move,
    encode_observation,
    layout_for_dims,
    legal_action_mask,
)
from rl.env import YearEndReviewEnv, heuristic_policy, random_legal_policy
from rl.model import PolicyValueMLP


LEARNER_ID = "p1"  # the evaluated model's seat (seating is shuffled, so it isn't always first)


def evaluate_win_rate(
    model: PolicyValueMLP,
    opponent_kind: str,
    *,
    table_size: int = 4,
    num_matches: int = 80,
    seed: int = 1234,
    device: torch.device | str = "cpu",
    style: Any = None,
    stats: dict[str, int] | None = None,
) -> float:
    """Match-win share of `model` (one seat, greedy unless `style`, an nn_agent.PlayStyle) against table_size - 1 opponents of `opponent_kind`
    ('random' or 'heuristic'). Shared wins count fractionally; the fair share is 1 / table_size.

    The same seed plays the same deals, so different models can be compared on identical games. Models with
    the original 4-seat layout are supported (for table sizes it covers), so new runs can be compared with
    the shipped checkpoints.

    With `stats`, counts the model's decisions ("moves") and how many of them knocked itself out
    ("self_defeating", rule_policy.is_self_defeating).
    """
    model.eval()
    layout = layout_for_dims(model.obs_dim, model.num_actions)
    if table_size > layout.max_seats:
        raise ValueError(f"This model's layout covers at most {layout.max_seats} players, not {table_size}.")
    rng = random.Random(seed)
    style_rng = random.Random(f"style:{seed}")  # own stream, so the style's randomness doesn't change the deals
    env = YearEndReviewEnv(seed=seed, table_sizes=(table_size,))
    wins = 0.0

    for _ in range(num_matches):
        env.reset(seed=rng.randint(0, 10**9))
        done = False
        while not done:
            pid = env.current_player_id()
            obs, mask = env.observe(pid)
            if pid == LEARNER_ID and style is not None:
                from rl.nn_agent import choose_action

                move = choose_action(model, layout, env.state, pid, style, style_rng)
                act = rule_policy.move_to_action_idx(env.state, pid, move)
            elif pid == LEARNER_ID and layout is CURRENT:
                act, _, _ = model.act(obs, mask, device=device, greedy=True)
            elif pid == LEARNER_ID:
                state = env.state
                own_act, _, _ = model.act(
                    encode_observation(state, pid, layout), legal_action_mask(state, pid, layout), device=device, greedy=True
                )
                act = rule_policy.move_to_action_idx(state, pid, action_idx_to_move(state, pid, own_act, layout))
            elif opponent_kind == "heuristic":
                act = heuristic_policy(obs, mask, env.state, pid, rng=rng)
            else:
                act = random_legal_policy(obs, mask, env.state, pid, rng=rng)
            if stats is not None and pid == LEARNER_ID:
                stats["moves"] = stats.get("moves", 0) + 1
                if rule_policy.is_self_defeating(env.state, pid, action_idx_to_move(env.state, pid, act, CURRENT)):
                    stats["self_defeating"] = stats.get("self_defeating", 0) + 1
            done, _ = env.step(act)
        winners = (env.state.get("match_winner") or {}).get("ids") or []
        if LEARNER_ID in winners:
            wins += 1.0 / len(winners)
    return wins / max(1, num_matches)


def evaluate_by_table_size(
    model: PolicyValueMLP,
    *,
    table_sizes: tuple[int, ...] = TABLE_SIZES,
    num_matches: int = 40,
    seed: int = 1234,
    device: torch.device | str = "cpu",
) -> dict[int, dict[str, float]]:
    """{table_size: {"random": win share, "heuristic": win share}} for every table size."""
    return {
        n: {
            kind: evaluate_win_rate(model, kind, table_size=n, num_matches=num_matches, seed=seed + 7 * n + k, device=device)
            for k, kind in enumerate(("random", "heuristic"))
        }
        for n in table_sizes
    }


def format_eval(results: dict[int, dict[str, float]]) -> str:
    """One line per table size, e.g. '  4p (fair 25%): vs random  61.0% | vs rule bot  31.0%'."""
    return "\n".join(
        f"      {n}p (fair {100 / n:4.1f}%): vs random {r['random'] * 100:5.1f}% | vs rule bot {r['heuristic'] * 100:5.1f}%"
        for n, r in results.items()
    )


def collect_rollout(
    model: PolicyValueMLP,
    opponent_pool: list[PolicyValueMLP],
    *,
    min_steps: int,
    gamma: float,
    gae_lambda: float,
    rng: random.Random,
    infer_device: torch.device,
    table_sizes: tuple[int, ...] = TABLE_SIZES,
    size_weights: tuple[float, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Collect self-play trajectories for the learning seat(s) with GAE advantages."""
    model.eval()
    env = YearEndReviewEnv(seed=rng.randint(0, 10**9), table_sizes=table_sizes, size_weights=size_weights)

    obs_buf: list[list[float]] = []
    mask_buf: list[list[bool]] = []
    act_buf: list[int] = []
    logp_buf: list[float] = []
    adv_buf: list[float] = []
    ret_buf: list[float] = []

    while len(obs_buf) < min_steps:
        env.reset(seed=rng.randint(0, 10**9))
        # Assign each seat a controller:
        # 50% pure self-play (every seat learns), 50% mixed league (one seat learns vs pool/heuristic/random)
        pure_self_play = rng.random() < 0.5
        seat_controllers: dict[str, Any] = {}
        learning_seats: set[str] = set()

        if pure_self_play:
            for pid in env.player_ids:
                seat_controllers[pid] = ("learner", model)
                learning_seats.add(pid)
        else:
            learner_seat = rng.choice(env.player_ids)
            seat_controllers[learner_seat] = ("learner", model)
            learning_seats.add(learner_seat)
            for pid in env.player_ids:
                if pid == learner_seat:
                    continue
                r = rng.random()
                if opponent_pool and r < 0.55:
                    seat_controllers[pid] = ("pool", rng.choice(opponent_pool))
                elif r < 0.85:
                    seat_controllers[pid] = ("heuristic", None)
                else:
                    seat_controllers[pid] = ("random", None)

        # Per-seat episode buffers
        ep: dict[str, dict[str, list[Any]]] = {
            pid: {"obs": [], "mask": [], "act": [], "logp": [], "val": [], "rew": []}
            for pid in learning_seats
        }

        done = False
        while not done:
            pid = env.current_player_id()
            obs, mask = env.observe(pid)
            kind, ctrl_model = seat_controllers[pid]
            if kind == "learner":
                act, logp, val = model.act(obs, mask, device=infer_device, greedy=False)
                ep[pid]["obs"].append(obs)
                ep[pid]["mask"].append(mask)
                ep[pid]["act"].append(act)
                ep[pid]["logp"].append(logp)
                ep[pid]["val"].append(val)
                ep[pid]["rew"].append(0.0)
            elif kind == "pool":
                act, _, _ = ctrl_model.act(obs, mask, device=infer_device, greedy=False)
            elif kind == "heuristic":
                act = heuristic_policy(obs, mask, env.state, pid, rng=rng)
            else:
                act = random_legal_policy(obs, mask, env.state, pid, rng=rng)

            done, rewards = env.step(act)
            # Attribute any round/match rewards to the most recent decision of each learning seat
            for lpid in learning_seats:
                if rewards[lpid] != 0.0 and ep[lpid]["rew"]:
                    ep[lpid]["rew"][-1] += rewards[lpid]

        # Compute GAE returns & advantages per learning seat
        for lpid in learning_seats:
            T = len(ep[lpid]["obs"])
            if T == 0:
                continue
            vals = ep[lpid]["val"]
            rews = ep[lpid]["rew"]
            advs = [0.0] * T
            gae = 0.0
            for t in reversed(range(T)):
                next_val = 0.0 if t == T - 1 else vals[t + 1]
                delta = rews[t] + gamma * next_val - vals[t]
                gae = delta + gamma * gae_lambda * gae
                advs[t] = gae
            rets = [advs[t] + vals[t] for t in range(T)]

            obs_buf.extend(ep[lpid]["obs"])
            mask_buf.extend(ep[lpid]["mask"])
            act_buf.extend(ep[lpid]["act"])
            logp_buf.extend(ep[lpid]["logp"])
            adv_buf.extend(advs)
            ret_buf.extend(rets)

    return {
        "obs": np.asarray(obs_buf, dtype=np.float32),
        "mask": np.asarray(mask_buf, dtype=np.bool_),
        "act": np.asarray(act_buf, dtype=np.int64),
        "logp": np.asarray(logp_buf, dtype=np.float32),
        "adv": np.asarray(adv_buf, dtype=np.float32),
        "ret": np.asarray(ret_buf, dtype=np.float32),
    }


def ppo_update(
    model: PolicyValueMLP,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    *,
    train_device: torch.device,
    epochs: int = 4,
    minibatch_size: int = 256,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.015,
) -> dict[str, float]:
    model.train()
    n = len(batch["act"])
    obs_t = torch.from_numpy(batch["obs"]).to(train_device)
    mask_t = torch.from_numpy(batch["mask"]).to(train_device)
    act_t = torch.from_numpy(batch["act"]).to(train_device)
    old_logp_t = torch.from_numpy(batch["logp"]).to(train_device)
    adv_t = torch.from_numpy(batch["adv"]).to(train_device)
    ret_t = torch.from_numpy(batch["ret"]).to(train_device)

    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    pi_losses: list[float] = []
    vf_losses: list[float] = []
    entropies: list[float] = []

    for _ in range(epochs):
        perm = torch.randperm(n, device=train_device)
        for start in range(0, n, minibatch_size):
            idx = perm[start : start + minibatch_size]
            logits, values = model(obs_t[idx], mask_t[idx])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act_t[idx])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - old_logp_t[idx])
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
            pi_loss = -torch.min(surr1, surr2).mean()
            vf_loss = nn.functional.mse_loss(values, ret_t[idx])
            loss = pi_loss + vf_coef * vf_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            pi_losses.append(float(pi_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            entropies.append(float(entropy.item()))

    return {
        "pi_loss": float(np.mean(pi_losses)),
        "vf_loss": float(np.mean(vf_losses)),
        "entropy": float(np.mean(entropies)),
    }


def train(
    *,
    iterations: int = 100,
    steps_per_iter: int = 4096,
    hidden_dim: int = 256,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    seed: int = 42,
    save_dir: Path = ROOT_DIR / "models",
    eval_every: int = 10,
    table_sizes: tuple[int, ...] = TABLE_SIZES,
    size_weights: tuple[float, ...] | None = None,
    eval_matches: int = 40,
    checkpoint_every: int = 0,
    force_cpu: bool = False,
) -> Path:
    """Train and save the final model as ppo.pt in save_dir (all three difficulties play this one model).

    With checkpoint_every > 0, also saves ckpt_iterNNNN.pt every that many rounds (and evaluates there), so a
    long run can be compared afterwards (rl/compare_checkpoints.py). Every evaluation is appended to
    save_dir/eval_log.jsonl. The learning step runs on the GPU when there is one (force_cpu=True: never); the
    practice games always run on the CPU.
    """
    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    # Single-step rollout inference is faster on CPU for a small MLP (no PCIe overhead)
    infer_device = torch.device("cpu")
    print(f"[PPO] OBS_DIM={OBS_DIM}, NUM_ACTIONS={NUM_ACTIONS}, train_device={train_device}, infer_device={infer_device}", flush=True)

    model = PolicyValueMLP(OBS_DIM, NUM_ACTIONS, hidden_dim=hidden_dim).to(train_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    opponent_pool: list[PolicyValueMLP] = []

    save_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for it in range(1, iterations + 1):
        # Collect rollout on CPU using an up-to-date CPU copy of weights
        infer_model = copy.deepcopy(model).to(infer_device)
        batch = collect_rollout(
            infer_model,
            opponent_pool,
            min_steps=steps_per_iter,
            gamma=gamma,
            gae_lambda=gae_lambda,
            rng=rng,
            infer_device=infer_device,
            table_sizes=table_sizes,
            size_weights=size_weights,
        )

        metrics = ppo_update(model, optimizer, batch, train_device=train_device)

        if it % 8 == 0:
            snap = copy.deepcopy(model).to(infer_device)
            snap.eval()
            opponent_pool.append(snap)
            if len(opponent_pool) > 8:
                opponent_pool.pop(0)

        is_checkpoint = checkpoint_every > 0 and it % checkpoint_every == 0
        if is_checkpoint:
            ckpt_path = save_dir / f"ckpt_iter{it:04d}.pt"
            model.save(ckpt_path, {"iteration": it, "checkpoint": True})
            print(f"[PPO] Saved checkpoint {ckpt_path}", flush=True)

        if it == 1 or it % eval_every == 0 or it == iterations or is_checkpoint:
            eval_cpu = copy.deepcopy(model).to(infer_device)
            results = evaluate_by_table_size(
                eval_cpu, table_sizes=table_sizes, num_matches=eval_matches, seed=100 + it, device=infer_device
            )
            elapsed = time.time() - t0
            print(
                f"[PPO] Iter {it:3d}/{iterations} ({elapsed:6.1f}s) | steps={len(batch['act'])} | "
                f"pi={metrics['pi_loss']:+.4f} vf={metrics['vf_loss']:.4f} ent={metrics['entropy']:.3f}\n"
                f"{format_eval(results)}",
                flush=True,
            )
            with open(save_dir / "eval_log.jsonl", "a", encoding="utf-8") as log:
                log.write(json.dumps({
                    "iteration": it,
                    "elapsed_s": round(elapsed, 1),
                    "eval_matches": eval_matches,
                    "win_rates": {str(n): r for n, r in results.items()},
                }) + "\n")

    final_path = save_dir / "ppo.pt"
    model.save(final_path, {"iteration": iterations})
    print(f"[PPO] Saved final model to {final_path}", flush=True)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MLP+PPO self-play AI for 《年终述职》")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--steps-per-iter", type=int, default=4096)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-matches", type=int, default=40, help="Evaluation matches per table size and opponent")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Also save ckpt_iterNNNN.pt every N rounds, for rl/compare_checkpoints.py (0: off)")
    parser.add_argument("--cpu", action="store_true",
                        help="Keep the GPU free: run the learning step on the CPU too (about 1%% slower)")
    parser.add_argument("--save-dir", type=Path, default=ROOT_DIR / "models",
                        help="Where to write ppo.pt (default: models/, which the game uses)")
    parser.add_argument("--table-sizes", type=int, nargs="+", default=list(TABLE_SIZES),
                        help="Table sizes to practise and evaluate (default: 3 4 5 6)")
    parser.add_argument("--size-weights", type=float, nargs="+", default=None,
                        help="Relative share of practice games per table size (default: equal)")
    args = parser.parse_args()
    if args.size_weights is not None and len(args.size_weights) != len(args.table_sizes):
        parser.error("--size-weights needs one weight per --table-sizes entry")

    train(
        iterations=args.iterations,
        steps_per_iter=args.steps_per_iter,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        seed=args.seed,
        save_dir=args.save_dir,
        eval_every=args.eval_every,
        table_sizes=tuple(args.table_sizes),
        size_weights=tuple(args.size_weights) if args.size_weights else None,
        eval_matches=args.eval_matches,
        checkpoint_every=args.checkpoint_every,
        force_cpu=args.cpu,
    )


if __name__ == "__main__":
    main()
