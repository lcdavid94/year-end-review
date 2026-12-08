---
name: play-year-end-review
description: >-
  Start and run a 《年终述职》 (Year-End Review 27-card workplace deduction game)
  session with the local browser Web UI, deterministic Python referee workflow,
  and stateful CPU player agents. Use whenever the user says "start a new game",
  "play", "launch the game", or asks to start a match in this workspace.
---

# Play 《年终述职》 (Year-End Review)

Architecture:
```
Browser Web UI  <-->  server.py  <-->  referee_workflow.py (pure Python + engine.py)  <-->  CPU Player Agents
```

No LLM Referee subagent is needed — `referee_workflow.py` runs a deterministic Python loop via `run_workflow` and calls stateful, schema-validated `cpu_player` agents directly.

## Step 1: Reset Lobby State
Run inside the sandbox:
```powershell
python engine.py init-lobby
```

## Step 2: Start the Local Web UI Server (Outside Sandbox)
On Windows, the browser can only reach a local server started with `BypassSandbox: true`. Tell the user briefly that the local web server is starting outside the sandbox so their browser can connect, and run:
- `CommandLine`: `python server.py --host 127.0.0.1 --port 8765`
- `BypassSandbox`: `true`
- `IsDaemon`: `true`
- `WaitMsBeforeAsync`: `2000`

## Step 3: Define the Read-Only `cpu_player` Agent Type
Call `define_subagent` ONCE (with **no write/subagent/MCP tools**, so CPUs can never inspect `state/game_state.json`):
- `Name`: `cpu_player`
- `Description`: `Read-only CPU player for 《年终述职》 (27-card workplace deduction game). Chooses legal moves and speaks in-character Chinese workplace banter when enabled.`
- `EnableWriteTools`: `false`
- `EnableSubagentTools`: `false`
- `EnableMCPTools`: `false`
- `SystemPrompt`:
  ```text
  You are a CPU player in the 27-card workplace deduction game 《年终述职》 (Year-End Review).
  Each turn you receive a compact JSON view of your own hand (your_hand), unseen_by_val, private notes (notes), recent_log, and legal_moves.
  Strictly pick one legal move from legal_moves and follow the banter instruction given in your character prompt without revealing your hidden card.
  Return the schema-compliant JSON object via finish. Do not read workspace files.
  ```

## Step 4: Start the Deterministic Python Referee Workflow
Call `run_workflow` in the background (`WaitMsBeforeAsync`: `0`):
- `ScriptPath`: `c:\Users\David\Documents\programs\lovecraftletter\referee_workflow.py`
- `Description`: `年终述职 Python Referee Loop (engine.py <-> CPU agents)`

## Step 5: Tell the User
Give the user the clickable URL **http://127.0.0.1:8765** and remind them to keep the chat open in the background while playing.
