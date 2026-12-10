#!/usr/bin/env python3
"""
Standalone 100% Offline Launcher for 《年终述职》 (PyTorch NN Opponents — Zero API Keys!).

Starts both in one process (connected via in-memory GameSession + asyncio.Queue):
1. Background asyncio RefereeController powered by local CPU PyTorch models (models/ppo_*.pt)
2. Local HTTP Web UI server (http://127.0.0.1:8765)

Usage:
    python play_offline.py
    python play_offline.py --port 8765 --default-difficulty nn_easy
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import threading
import webbrowser

from game_session import GameSession
from referee_runner import RefereeController
from rl.nn_agent import MODELS_DIR, make_nn_agent_factory
from server import make_server


def _start_referee_thread(
    *,
    session: GameSession,
    models_dir: Path,
    default_checkpoint: str,
    stop_flag: threading.Event,
    ready_flag: threading.Event,
) -> threading.Thread:
    def _runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_evt = asyncio.Event()

        def _watch_stop() -> None:
            stop_flag.wait()
            loop.call_soon_threadsafe(stop_evt.set)

        threading.Thread(target=_watch_stop, daemon=True).start()

        factory = make_nn_agent_factory(
            models_dir=models_dir,
            default_checkpoint=default_checkpoint,
        )
        ctrl = RefereeController(
            agent_factory=factory,
            session=session,
            log_fn=lambda msg: print(msg, flush=True),
            cpu_timeout_s=10.0,
        )
        try:
            loop.run_until_complete(ctrl.run(stop_event=stop_evt, ready_flag=ready_flag))
        finally:
            loop.close()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return t


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 《年终述职》 100% offline against local PyTorch NN bots")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--default-difficulty",
        choices=["nn_easy", "nn_medium", "nn_hard"],
        default="nn_easy",
        help="Checkpoint used if a seat selects a non-NN model in offline mode",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    args = parser.parse_args()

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

    session = GameSession()
    stop_flag = threading.Event()
    ready_flag = threading.Event()
    _start_referee_thread(
        session=session,
        models_dir=MODELS_DIR,
        default_checkpoint=default_ckpt,
        stop_flag=stop_flag,
        ready_flag=ready_flag,
    )
    if not ready_flag.wait(timeout=5.0):
        raise SystemExit("Timed out waiting for referee event loop to start.")

    url = f"http://{args.host}:{args.port}"
    print(f"《年终述职》 Offline NN Mode running at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    httpd = make_server(args.host, args.port, session)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...", flush=True)
    finally:
        stop_flag.set()
        httpd.server_close()


if __name__ == "__main__":
    main()
