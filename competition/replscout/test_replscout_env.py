"""CPU check of replscout_env.py inside Halo's image: one made-up and one real task, a python call and a submit."""
import json
import sys

sys.path.insert(0, "/code")
import replscout_env  # noqa: F401
import suites
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment

env = build_environment("replscout", EnvironmentConfig(environment_type="replscout", max_turns=12).to_env_config())
print("tools", [t["function"]["name"] for t in env.get_tools_schema()])
for task in ["broad:500001", "real-train3:3"]:
    suite, seed = task.split(":")
    inst = suites.make_instance(suite, int(seed))
    prompt = f"A Python library named `{inst['library']}` is installed (import {inst['library']}).\n\n{inst['task']}"
    ids, steps = env.reset([prompt], [{"task": task, "answer": inst["answer"]}])
    call = {"id": "a1", "type": "function", "function": {"name": "python", "arguments": json.dumps({"code": f"import {inst['library']}\nprint(1+1)"})}}
    out = env.step(ids, [""], [{"tool_calls": [call], "task": task, "answer": inst["answer"]}])[0]
    traj = env.get_trajectories(ids)[0]
    print(task, "done", out.done, "last", [m.content[:80] for m in traj.messages[-1:]])
    for answer, label in [(inst["answer"], "right")]:
        sub = {"id": "a2", "type": "function", "function": {"name": "submit", "arguments": json.dumps({"answer": answer})}}
        out = env.step(ids, [""], [{"tool_calls": [sub], "task": task, "answer": inst["answer"]}])[0]
        traj = env.get_trajectories(ids)[0]
        if hasattr(env, "settle"):
            env.settle(ids)
        print(task, label, "done", out.done, "reward", traj.total_reward, "info", {k: traj.info.get(k) for k in ("submitted", "final_response")})
    env.cleanup(ids)
# a wrong answer
inst = suites.make_instance("broad", 500002)
prompt = f"A Python library named `{inst['library']}` is installed (import {inst['library']}).\n\n{inst['task']}"
ids, _ = env.reset([prompt], [{"task": "broad:500002", "answer": inst["answer"]}])
sub = {"id": "b1", "type": "function", "function": {"name": "submit", "arguments": json.dumps({"answer": inst["answer"] + 1})}}
out = env.step(ids, [""], [{"tool_calls": [sub], "task": "broad:500002", "answer": inst["answer"]}])[0]
traj = env.get_trajectories(ids)[0]
if hasattr(env, "settle"):
    env.settle(ids)
print("wrong", "done", out.done, "reward", traj.total_reward)
print("ENV_TEST_DONE")
