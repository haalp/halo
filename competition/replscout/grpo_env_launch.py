"""Run Halo's environmental GRPO script with the replscout environment registered (see replscout_env.py).

    torchrun --nproc_per_node=1 competition/replscout/grpo_env_launch.py competition/replscout/grpo_ministral8b.yaml
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import replscout_env  # noqa: E402,F401  registers "replscout"
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
