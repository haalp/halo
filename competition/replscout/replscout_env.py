"""The replscout task as a Halo environment, for multi-turn online RL (Async GRPO with Environments).

Same tools, prompt and step limit as the evaluation (agent.py): a persistent Python REPL with the task's library
importable (`python`) and `submit(answer: int)`, which ends the episode. The grade is 1 when the submitted integer
equals the task's answer, else 0; an episode that never submits grades 0. `python_call_cost` (environment_kwargs)
subtracts a fixed amount per python call from the episode's reward. The REPL is the same local sandbox the
evaluation jobs use (sandbox.ReplSession, one interpreter per package set from REPLSCOUT_PYTHON_<image>).

Rows: {"prompt": <the user message>, "answer": <int>, "task": "<suite>:<seed>"}, with `context_fields: [task]`.
Importing this module registers the environment as `replscout` (grpo_env_launch.py imports it before Halo's script).
"""

from __future__ import annotations

import uuid
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

import suites
from agent import BASE_PROMPT, TOOLS
from sandbox import ReplSession

TOOL_TEXT = {t["function"]["name"]: t["function"] for t in TOOLS}
NO_OUTPUT = "(no output)"


class ReplScoutEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 12
    requires_answer = True

    def __init__(self, backend: str = "local", code_timeout: float = 10.0, python_call_cost: float = 0.0, **kwargs):
        self.backend = backend
        self.code_timeout = code_timeout
        if python_call_cost < 0:
            raise ValueError("python_call_cost is a cost: give it as a positive number")
        self.python_call_cost = python_call_cost
        self._repls: dict[str, ReplSession] = {}
        registry = NativeToolRegistry()
        registry.register(NativeTool(
            name="python", description=TOOL_TEXT["python"]["description"],
            parameters=[ToolParameter(name="code", type="string", description="Python source to execute")],
            handler=self._run_python))
        registry.register(NativeTool(
            name="submit", description=TOOL_TEXT["submit"]["description"],
            parameters=[ToolParameter(name="answer", type="integer", description="The final integer")],
            handler=self._submit))
        kwargs.setdefault("system_prompt", BASE_PROMPT)
        kwargs.setdefault("max_tool_calls_per_turn", 5)
        super().__init__(tool_registry=registry, **kwargs)

    # --- tools -------------------------------------------------------------------------------------------------
    def _current(self) -> Trajectory:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("a replscout tool ran outside an episode")
        return trajectory

    def _run_python(self, code: str) -> str:
        trajectory = self._current()
        if trajectory.info.get("submitted") is not None:
            return "Ignored: the task already ended."
        repl = self._repls.get(trajectory.info.get("repl_key", ""))
        if repl is None:
            return "The REPL is not available."
        output, _failed = repl.run(code, timeout=self.code_timeout)
        return output if output.strip() else NO_OUTPUT

    def _submit(self, answer: Any) -> str:
        trajectory = self._current()
        if trajectory.info.get("submitted") is None:
            trajectory.info["submitted"] = str(answer).strip()
        return "Answer recorded."

    def _book_tool_call(self, trajectory: Trajectory, tool: str, success: bool, fault=None) -> float:
        """Every python call costs python_call_cost, so looking around has a price and a known API is used directly."""
        reward = super()._book_tool_call(trajectory, tool, success, fault)
        return reward - self.python_call_cost if tool == "python" and fault is None else reward

    # --- episode -----------------------------------------------------------------------------------------------
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        suite, seed = str((context or {})["task"]).rsplit(":", 1)
        instance = suites.make_instance(suite, int(seed))
        key = uuid.uuid4().hex
        self._repls[key] = ReplSession(instance["library"], instance["source"], backend=self.backend,
                                       files=instance.get("files"), image=instance.get("image"))
        trajectory.info["repl_key"] = key
        trajectory.info["submitted"] = None
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if trajectory.info.get("submitted") is not None and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = trajectory.info["submitted"]
            self._close_repl(trajectory)
            return StepOutcome(trajectory=trajectory, reward=outcome.reward, done=True, truncated=False, info=outcome.info)
        return outcome

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """A reply without a tool call does not answer the task: the episode ends ungraded (0), as in the evaluation,
        where a model that stops calling tools never submits."""
        trajectory.info[COMPLETED_KEY] = False
        trajectory.info["final_response"] = None
        self._close_repl(trajectory)
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})

    def _close_repl(self, trajectory: Trajectory) -> None:
        repl = self._repls.pop(trajectory.info.get("repl_key", ""), None)
        if repl is not None:
            repl.close()

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is not None:
            self._close_repl(trajectory)
        super()._release_episode(episode_id)

    def close(self) -> None:
        for repl in list(self._repls.values()):
            repl.close()
        self._repls.clear()
        super().close()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        task = str((trajectory.info.get("context") or {}).get("task", ""))
        metrics["outcome/submitted"] = 1.0 if trajectory.info.get("submitted") is not None else 0.0
        metrics["outcome/real_package"] = 1.0 if task.startswith("real") else 0.0
        return metrics


register_environment("replscout", lambda env_config: ReplScoutEnvironment(**env_config))
