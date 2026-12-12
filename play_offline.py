#!/usr/bin/env python3
"""
Standalone 100% Offline Launcher for 《年终述职》 (PyTorch NN Opponents — Zero API Keys!).

Starts both in one process (connected via an in-memory GameRegistry of GameSessions + asyncio.Queues):
1. One background asyncio loop running a RefereeController per game, powered by local CPU PyTorch models (models/ppo_*.pt)
2. Local HTTP Web UI server (http://127.0.0.1:8765)

Usage:
    python play_offline.py
    python play_offline.py --port 8765 --default-difficulty nn_easy
    python play_offline.py --public-url https://example.trycloudflare.com   # invite friends via a tunnel
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import webbrowser

from game_registry import GameRegistry
from referee_runner import RefereeController
from rl.nn_agent import MODELS_DIR, make_nn_agent_factory
from rule_bot import with_rule_bot
from server import make_server


def _start_referee_loop(*, ready_flag: threading.Event) -> asyncio.AbstractEventLoop:
    """Run one shared asyncio loop in a daemon thread; every game's referee is a task on it."""
    loop = asyncio.new_event_loop()

    def _runner() -> None:
        asyncio.set_event_loop(loop)
        loop.call_soon(ready_flag.set)
        loop.run_forever()

    threading.Thread(target=_runner, daemon=True).start()
    return loop


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 《年终述职》 100% offline against local PyTorch NN bots")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to listen on. Keep 127.0.0.1 behind a tunnel; use 0.0.0.0 to accept LAN/tailnet connections",
    )
    parser.add_argument(
        "--public-url",
        default=None,
        help="Address friends use to reach this server (e.g. your tunnel URL); used for invite links",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--default-difficulty",
        choices=["nn_easy", "nn_medium", "nn_hard"],
        default="nn_easy",
        help="Checkpoint used if a seat selects a non-NN model in offline mode",
    )
    parser.add_argument("--max-games", type=int, default=64, help="Maximum concurrent games kept in memory")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    args = parser.parse_args()
    if args.public_url and not args.public_url.startswith(("http://", "https://")):
        parser.error("--public-url must start with http:// or https:// (e.g. https://example.trycloudflare.com)")

    ckpt_map = {
        "nn_easy": "ppo_easy.pt",
        "nn_medium": "ppo_medium.pt",
        "nn_hard": "ppo_hard.pt",
    }
    default_ckpt = ckpt_map[args.default_difficulty]
    if not (MODELS_DIR / default_ckpt).exists():
        raise SystemExit(
            f"Model file {MODELS_DIR / default_ckpt} not found. "
            "Run `python rl/train_ppo.py` first to train the local PyTorch models."
        )

    # AI seats set to "rule" use the temporary rule bot; all others use the neural networks.
    factory = with_rule_bot(make_nn_agent_factory(models_dir=MODELS_DIR, default_checkpoint=default_ckpt))
    registry = GameRegistry(
        lambda session: RefereeController(
            agent_factory=factory,
            session=session,
            log_fn=lambda msg: print(msg, flush=True),
            cpu_timeout_s=10.0,
        ),
        max_games=args.max_games,
        log_fn=lambda msg: print(msg, flush=True),
    )
    ready_flag = threading.Event()
    loop = _start_referee_loop(ready_flag=ready_flag)
    if not ready_flag.wait(timeout=5.0):
        raise SystemExit("Timed out waiting for referee event loop to start.")
    registry.attach_loop(loop)

    local_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{local_host}:{args.port}"
    print(f"《年终述职》 Offline NN Mode running at {url} (Ctrl+C to stop)", flush=True)
    if args.public_url:
        print(f"Invite links will use {args.public_url.rstrip('/')}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    httpd = make_server(args.host, args.port, registry, args.public_url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        registry.shutdown()
        httpd.server_close()
        loop.call_soon_threadsafe(loop.stop)


if __name__ == "__main__":
    main()
