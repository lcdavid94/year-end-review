"""
Antigravity run_workflow entry script for 《年终述职》 (Year-End Review Card Game).

Architecture:
    Browser UI <--> server.py <--> referee_workflow.py (engine.py) <--> CPU Player Agents

Run via `run_workflow(ScriptPath=..., Description=...)` after defining the read-only
`cpu_player` subagent type (EnableWriteTools=False, EnableSubagentTools=False, EnableMCPTools=False).
"""

import sys
from pathlib import Path

workspace_root = Path(WORKSPACES[0]) if WORKSPACES else Path.cwd()
if str(workspace_root) not in sys.path:
    sys.path.insert(0, str(workspace_root))

from referee_runner import RefereeController  # noqa: E402


def workflow_agent_factory(standing_prompt: str, role: str, model: str):
    """Create a stateful, schema-validated Antigravity agent for one CPU player."""
    cpu = agent(
        prompt=standing_prompt,
        role=role,
        type_name="cpu_player",
        model=model,
    )

    async def call_turn(turn_prompt: str, schema: dict):
        return await cpu(turn_prompt, schema)

    return call_turn


phase("年终述职 · Python Referee Loop")
process_existing = bool(args.get("process_existing", False)) if isinstance(args, dict) else False

controller = RefereeController(
    agent_factory=workflow_agent_factory,
    log_fn=lambda msg: log(msg),
)

await controller.run_forever(process_existing=process_existing)
