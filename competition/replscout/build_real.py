"""Write the tasks of the `real` suite with their answers. Run inside the sandbox image, where the pinned
packages are installed:  python build_real.py START END > realpkg_tasks.jsonl"""

import json
import sys

import realpkg

start, end = int(sys.argv[1]), int(sys.argv[2])
for seed in range(start, end):
    task = realpkg.make_task(seed)
    scope: dict = {}
    exec(task["solution"], scope)
    answer = scope["answer"]
    if type(answer) is not int:
        raise SystemExit(f"{task['id']} ({task['template']}): the answer is {type(answer).__name__}, not int")
    task["answer"] = answer
    print(json.dumps(task))
