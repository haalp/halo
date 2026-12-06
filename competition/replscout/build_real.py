"""Write tasks on real packages with their answers. Run inside the sandbox image that has the pinned packages:
    python build_real.py realpkg 8000 8234 > realpkg_tasks.jsonl          (image replscout-real:1)
    python build_real.py realtrain 0 1620 > realtrain_tasks.jsonl        (image replscout-realtrain:1)
"""

import importlib
import json
import sys

module = importlib.import_module(sys.argv[1])
for seed in range(int(sys.argv[2]), int(sys.argv[3])):
    task = module.make_task(seed)
    scope: dict = {}
    exec(task["solution"], scope)
    answer = scope["answer"]
    if type(answer) is not int:
        raise SystemExit(f"{task['id']} ({task['template']}): the answer is {type(answer).__name__}, not int")
    task["answer"] = answer
    print(json.dumps(task))
