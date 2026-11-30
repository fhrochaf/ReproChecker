"""Gate nodes: pause after a stage for human review (or pass through in auto mode).

A gate is its own node because LangGraph re-executes the interrupted node
from the start on resume; gates do no work before `interrupt()`, so that's
harmless. The resume value is a `GateDecision`:

    approve -> continue to the next stage (edited output files are detected
               from their hashes and recorded in manifest.json)
    rerun   -> run the stage again, with optional feedback for its agent
    abort   -> stop the run
"""

from __future__ import annotations

from langgraph.graph import END
from langgraph.types import Command, interrupt

from ..runs import Run
from .state import RunState

ACTIONS = ("approve", "rerun", "abort")


def gate_name(stage: str) -> str:
    return f"review_{stage}"


def make_gate(stage: str, next_node: str):
    def gate(state: RunState) -> Command:
        run = Run(state["run_dir"])
        if run.config.gate_mode(stage) == "auto":
            run.record_gate(stage, "approve", mode="auto")
            return Command(goto=next_node)

        run.set_status(f"waiting_review:{stage}")
        outputs = list(run.manifest["stages"][stage].get("outputs", {}))
        decision = interrupt(
            {
                "stage": stage,
                "outputs": outputs,
                "message": f"Review the outputs of '{stage}'. You can edit them on disk before approving.",
                "actions": list(ACTIONS),
            }
        )
        action = (decision or {}).get("action")
        feedback = (decision or {}).get("feedback")
        if action not in ACTIONS:
            raise ValueError(f"Unknown gate action {action!r}; expected one of {ACTIONS}")
        run.record_gate(stage, action, feedback)

        if action == "approve":
            run.set_status("running")
            return Command(goto=next_node)
        if action == "rerun":
            run.set_status("running")
            # Feedback stacks: the agent gets every feedback given for this stage so far, not only the latest.
            fb = {**state.get("feedback", {}), stage: run.stacked_feedback(stage)}
            return Command(goto=stage, update={"feedback": fb})
        run.set_status("aborted")
        return Command(goto=END)

    gate.__name__ = gate_name(stage)
    return gate
