# 《年终述职》（Year-End Review）— 27-Card Workplace Deduction Game

A browser card game for 3–6 seats: play alone against local AI opponents, or invite friends to take some of the seats. Zero API keys, zero cloud dependencies.

AI seats use local PyTorch neural networks (easy / medium / hard). The networks only know four seats so far, so at 5–6 player tables pick **rule（规则 AI · 测试用）** for AI seats: a simple rule-based bot meant for testing until the networks are retrained for bigger tables.

> 📖 **背景故事与完整中文规则**：参见 [RULES_ZH.md](RULES_ZH.md)

## Quick Start

```bash
python play_offline.py
```

This starts the local web server and background referee at `http://127.0.0.1:8765` and opens your browser automatically. Use `--no-browser` to skip auto-opening.

Pick the number of players (人数, 4 by default) in the lobby; every seat but yours starts open for friends. To play solo, press **用 AI 补满空位** (fill empty seats with AI), then **开始述职**.

Each browser tab gets its own game, identified by `?game=<id>` in the URL (reload or bookmark it to keep playing the same game). Several games can run at once; games idle for 6 hours are cleaned up when room is needed (`--max-games`, default 64).

## Play Online with Friends

Whoever runs the server is the **host**. Friends join through an invite link; the game itself always runs on the host's machine.

1. **Make the server reachable** with a tunnel (no router changes needed). Either:
   - **cloudflared** (anyone with the link can connect): `cloudflared tunnel --url http://127.0.0.1:8765` prints a `https://<random>.trycloudflare.com` address.
   - **Tailscale** (only people on your tailnet, or whom you share the machine with): `tailscale serve 8765` serves it at `https://<machine>.<tailnet>.ts.net` (see `tailscale serve --help` for your version).
2. **Start the game with that address** so invite links point to it:
   ```bash
   python play_offline.py --public-url https://<your-tunnel-address>
   ```
   (Alternatively, open the game yourself through the tunnel address; invite links then use it automatically.)
3. **In the lobby**, pick the number of players; every seat but yours starts open: copy the **invite link** and send it. Each friend enters a name and takes the first open seat. Put an AI in any seat you won't fill (per seat, or **用 AI 补满空位** for all remaining ones); you can't start while a seat is still open.
4. **Only the host** changes seats, starts matches, deals the next round, and returns everyone to the lobby.

Things to know:
- Your seat lives in your browser (a per-seat key in local storage). Reloading keeps it; another browser or device does not.
- If a friend disconnects, their seat shows **离线** and the table **waits for them** — there is no AI takeover. If they can't get back in (e.g. different device), the host can press **重新开放座位** on their seat: the next person to open the invite link takes that seat over with the same cards.
- The host's seat can't be reopened. If the host loses their seat (e.g. clears browser data), nobody can deal or change seats any more; start a new game instead.
- Anyone with the invite link can take an open or reopened seat, so share it only with the people you're playing with, and stop the tunnel when you're done.
- Keep `--host 127.0.0.1` (the default) behind a tunnel. Use `--host 0.0.0.0` only to accept direct connections on your LAN or tailnet.

## Features

- **27-card workplace satire deck**:
  - **Sane tokens (2 to win)**: `清醒标记` — leave on time and still get a great review
  - **Insane tokens (3 to win)**: `疯狂标记` — promoted, but lost your hair
  - **Sanity Check (`半夜看群`)**: Insane players flip 1 deck card per Other World card in their discard at turn start; flipping an Other World card eliminates them
- **3 local PyTorch PPO difficulty levels** (CPU inference, <1ms per move), all playing one model (`models/ppo.pt`, any table size from 3 to 6) with different amounts of randomness:
  - `nn_easy` — default; mostly random moves, but never one that knocks itself out
  - `nn_medium` — the model's choice about two moves in three
  - `nn_hard` — always the model's top move
  - Measured against rule bots (win share ÷ fair share, 3–6 players): easy ≈ 0.6, medium ≈ 0.9, hard ≈ 1.2
- **Backend-driven step-by-step pacing**: smooth solid card animations, sanity check reveals, target highlights, speech bubbles, modal result overlay, and live human-view card counter.

## Project Structure

- [play_offline.py](play_offline.py) — Single entry point (HTTP server + `GameRegistry` + shared referee event loop + local NN bots)
- [game_registry.py](game_registry.py) — Thread-safe registry of concurrent games: one `GameSession` + `RefereeController` task per game id, idle reaping
- [game_session.py](game_session.py) — Thread-safe in-memory state, monotonic `state_version`, and synchronous move validation
- [server.py](server.py) — HTTP handler & `make_server()` factory serving `static/`, `/api/config`, `POST /api/games`, and game-scoped `/api/games/<id>/{state,move,new-game,next-round,lobby}`
- [engine.py](engine.py) — Deterministic 27-card rules engine emitting structured turn/move events
- [presentation.py](presentation.py) — Pure visual-beat projector & privacy filter for animations
- [referee_runner.py](referee_runner.py) — Async referee controller animating engine events and driving CPU turns
- [themes.py](themes.py) & [themes/zh.json](themes/zh.json) — Chinese workplace card catalog & UI strings
- [rl/](rl/) — PyTorch MLP + PPO self-play environment, observation encoder, trainer (`rl/train_ppo.py`), and CPU inference wrapper (`rl/nn_agent.py`)
- [static/](static/) — Web UI (`index.html`, `styles.css`, `app.js`, `img/`)
- [tests/](tests/) — Unit test suite

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Retraining the Local AI (Optional)

```bash
python rl/train_ppo.py --iterations 100 --steps-per-iter 4096
```

This writes `models/ppo.pt`. To try longer runs without touching the shipped model, train into `runs/` (git-ignored), save checkpoints, and compare them on identical games:

```bash
python rl/train_ppo.py --save-dir runs/long --iterations 1000 --checkpoint-every 100 --eval-every 25
python rl/compare_checkpoints.py runs/long
```

After replacing the model, re-check the difficulty levels (`DIFFICULTY_DEFAULTS` in `rl/nn_agent.py`):

```bash
python rl/calibrate_difficulty.py
```
